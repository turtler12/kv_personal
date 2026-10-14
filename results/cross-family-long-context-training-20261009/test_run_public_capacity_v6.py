"""CPU regressions for placement-only capacity admission and execution."""

from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import run_public_capacity_v6 as capacity
from test_long_context_runtime import ToyReceiver, _capture, _mapper, _questions


@pytest.fixture(autouse=True)
def execution_policy(monkeypatch: pytest.MonkeyPatch):
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    monkeypatch.setenv(capacity.ALLOCATOR_ENVIRONMENT, capacity.ALLOCATOR_VALUE)
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def _metrics() -> dict[str, Any]:
    return {
        "contexts": 4, "questions": 32, "supervised_tokens": 64,
        "ce": 2.0, "mse": 3.0, "hinge": 4.0, "loss": 2.55,
        "gradient_norm": 0.7,
    }


def _campaign(tmp_path: Path) -> Path:
    output = tmp_path / "capacity-v6"
    output.mkdir()
    capacity.smoke.write_new(output / "RESERVED.json", {"status": "reserved"})
    return output


def _run_args(tmp_path: Path) -> dict[str, Any]:
    return {
        "output": tmp_path / "capacity",
        "public_manifest": tmp_path / "public-manifest.json",
        "source_model": tmp_path / "source",
        "target_model": tmp_path / "target",
        "canonical_qualification_done": tmp_path / "canonical" / "DONE.json",
        "canonical_qualification_done_sha256": "c" * 64,
    }


def test_closure_preserves_exact_v3_sources_and_adds_only_v5_and_this_runner() -> None:
    old = capacity.predecessor.source_index()
    actual = capacity.source_index(old)
    assert set(actual) - set(old) == {
        "long_context_runtime_v5.py", "run_public_capacity_v6.py",
    }
    assert all(actual[name] == value for name, value in old.items())
    assert actual["long_context_runtime_v5.py"]["sha256"] == capacity.RUNTIME_V5_SHA256
    assert actual["run_public_capacity_v3.py"]["sha256"] == capacity.CAPACITY_V3_SHA256
    assert all(capacity.training.sha(Path(value["path"])) == value["sha256"]
               for value in actual.values())
    assert not any("mlp_chunk" in name or "runtime_v4" in name or "capacity_v5" in name
                   for name in actual)


@pytest.mark.parametrize("mutation", ["unresolved", "digest", "origin", "old_closure"])
def test_source_admission_refuses_unresolved_changed_or_rebound_helpers(
    monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    old = capacity.predecessor.source_index()
    if mutation == "unresolved":
        monkeypatch.setattr(capacity, "RUNTIME_V5_SHA256", None)
    elif mutation == "digest":
        monkeypatch.setattr(capacity, "RUNTIME_V5_SHA256", "0" * 64)
    elif mutation == "origin":
        monkeypatch.setattr(capacity.implementation, "__file__", "/tmp/long_context_runtime_v5.py")
    else:
        old = copy.deepcopy(old)
        old["long_context_runtime_v3.py"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source pin|source origin|source closure"):
        capacity.source_index(old)


def test_no_failed_mlp_dependency_or_global_rebinding_and_fixed_matrix() -> None:
    source = inspect.getsource(capacity)
    tree = ast.parse(source)
    imports = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
               for alias in node.names]
    assert set(imports) & {
        "qwen_mlp_chunk_v1", "long_context_runtime_v4", "run_public_capacity_v5",
        "verify_qwen_mlp_qualification_v1", "qualify_qwen_mlp_chunk_v1",
    } == set()
    assert "torch.cuda.empty_cache" not in source
    assert "predecessor.implementation =" not in source
    assert "predecessor.run(" not in source
    assert capacity.SCHEMA == "long-context-public-capacity/v6"
    assert capacity.CAPACITY_MATRIX == {
        "budgets": [8192, 16384, 32768, 49152, 65536],
        "contexts_per_budget": 4, "questions_per_context": 8,
        "questions_per_full_update": 32, "supervised_tokens_per_full_update": 64,
        "optimizer_steps_per_budget": 2, "full_objective_updates_per_budget": 1,
        "canonical_token_chunk_size": 1024,
    }
    expected_counts = [10, 12, 12, 12, 12, 11, 11]
    mapping = capacity.PLACEMENT_POLICY["target_device_map"]
    assert [sum(value == device for key, value in mapping.items() if key.startswith("model.layers."))
            for device in range(1, 8)] == expected_counts
    assert mapping["model.embed_tokens"] == 1 and mapping["lm_head"] == mapping["model.norm"] == 7
    assert set(inspect.signature(capacity.run).parameters) == set(_run_args(Path("/tmp")))


@pytest.mark.parametrize("mutation", ["allocator", "bf16", "cuda", "host", "leases"])
def test_admission_refuses_before_qualification_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    monkeypatch.setattr(capacity.training, "sha", lambda _path: capacity.smoke.MACHINE_SHA256)
    monkeypatch.setattr(capacity.torch.cuda, "is_initialized", lambda: mutation == "cuda")
    monkeypatch.setattr(capacity.predecessor, "source_index",
                        lambda: pytest.fail("source/evidence read before admission"))
    if mutation == "allocator":
        monkeypatch.delenv(capacity.ALLOCATOR_ENVIRONMENT)
    elif mutation == "bf16":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    elif mutation == "host":
        monkeypatch.setattr(capacity.training, "sha", lambda _path: "0" * 64)
    elif mutation == "leases":
        monkeypatch.delenv("LONG_CONTEXT_CAMPAIGN_LOCK_FD", raising=False)
        monkeypatch.delenv("LONG_CONTEXT_GPU_LOCK_FDS_JSON", raising=False)
    with pytest.raises(ValueError):
        capacity.run(**_run_args(tmp_path))
    assert not (tmp_path / "capacity").exists()


def test_runtime_binding_uses_new_map_admission_not_old_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = {
        "actual_target_device_map": capacity.PLACEMENT_POLICY["target_device_map"],
        "qwen_mlp": {"chunk_wrapper_installed": False},
        "bf16_reduced_precision_reduction": True,
        "placement_change_only": True,
    }
    calls: list[Any] = []
    runtime = SimpleNamespace(source=SimpleNamespace(
        parameters=lambda: [SimpleNamespace(device=torch.device("cuda:0"))]))
    config = {"target_runtime_config": "fixture"}

    def verify(actual: Any, settings: Any) -> dict[str, Any]:
        calls.append((actual, settings))
        return binding

    monkeypatch.setattr(capacity.implementation, "verify_rebalanced_runtime", verify)
    monkeypatch.setattr(capacity.training, "validate_runtime_binding",
                        lambda *_args: pytest.fail("old-map admission invoked"))
    monkeypatch.setattr(capacity.predecessor, "verify_loaded_runtime",
                        lambda *_args: pytest.fail("old capacity runtime admission invoked"))
    assert capacity.verify_loaded_runtime(runtime, config) is binding
    assert calls == [(runtime, config)]
    binding["actual_target_device_map"] = (
        capacity.predecessor.implementation.contiguous_balanced_qwen_device_map(80))
    with pytest.raises(ValueError, match="native rebalanced"):
        capacity.verify_loaded_runtime(runtime, config)


def test_capture_dispatches_runtime_v5_without_mutating_v3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CharacterTokenizer:
        def __call__(self, text: str, **_kwargs: Any) -> dict[str, Any]:
            return {"input_ids": list(range(len(text))),
                    "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    runtime = SimpleNamespace(source=ToyReceiver(), target=ToyReceiver())
    marker = {"source": torch.zeros(2, 3, 8), "target": torch.zeros(2, 3, 8)}
    calls: list[Any] = []
    original = capacity.predecessor.implementation.capture_training_pair_cpu

    def capture(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        calls.append((args, kwargs))
        return marker

    monkeypatch.setattr(capacity.implementation, "capture_training_pair_cpu", capture)
    assert capacity.capture_case(runtime, CharacterTokenizer(), CharacterTokenizer(),
                                 {"prefix": "abc"}, token_chunk_size=1024) is marker
    assert len(calls) == 1 and calls[0][1] == {"token_chunk_size": 1024}
    assert capacity.predecessor.implementation.capture_training_pair_cpu is original


def test_actual_four_context_backward_retains_real_adamw_moments() -> None:
    mapper = _mapper()
    capacity.initialize_random_mapper(mapper)
    assert {name for name, parameter in mapper.named_parameters() if parameter.requires_grad} == {"down", "up"}
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    capacity.prime_optimizer(optimizer, mapper)
    resident = capacity.moment_storages(optimizer, mapper)
    captures = [_capture(tokens, 6101 + index) for index, tokens in enumerate((3, 4, 5, 6))]
    groups: Any = [_questions(index) for index in range(4)]
    result = capacity.full_update_with_resident_moments(
        mapper, ToyReceiver(), captures, groups, optimizer, resident)
    assert (result["metrics"]["contexts"], result["metrics"]["questions"],
            result["metrics"]["supervised_tokens"]) == (4, 32, 64)
    assert result["optimizer_state_before"]["parameters"]["down"]["step"] == 1
    assert result["optimizer_state_after"]["parameters"]["down"]["step"] == 2
    assert capacity.moment_storages(optimizer, mapper) == resident
    assert result["primed_moment_storages_retained"] is True


def test_replaced_moments_refused_before_receiver_forward() -> None:
    mapper = _mapper()
    capacity.initialize_random_mapper(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    capacity.prime_optimizer(optimizer, mapper)
    resident = capacity.moment_storages(optimizer, mapper)
    optimizer.state[mapper.down]["exp_avg"] = optimizer.state[mapper.down]["exp_avg"].clone()
    with pytest.raises(ValueError, match="replaced before full backward"):
        capacity.full_update_with_resident_moments(mapper, None, None, None, optimizer, resident)


def test_five_budgets_have_new_schema_and_immutable_hash_bound_receipts(tmp_path: Path) -> None:
    output = _campaign(tmp_path)
    seen: list[int] = []

    def run_one(budget: int) -> dict[str, Any]:
        seen.append(budget)
        return {"metrics": _metrics(), "placement_policy": capacity.PLACEMENT_POLICY}

    completed = capacity.execute_budgets(output, run_one)
    assert seen == list(capacity.BUDGETS)
    before = {}
    for record in completed:
        stage = output / f"budget-{record['budget']:05d}"
        done = capacity.read(stage / "DONE.json")
        report = capacity.read(stage / "RESULT.json")
        assert done["schema_version"] == report["schema_version"] == capacity.SCHEMA
        assert record["done_sha256"] == capacity.training.sha(stage / "DONE.json")
        assert done["result_sha256"] == capacity.training.sha(stage / "RESULT.json")
        assert report["placement_policy"] == capacity.PLACEMENT_POLICY
        assert report["fixed_qwen_mlp_chunking"] is False
        before[str(stage)] = (stage / "DONE.json").read_bytes()
    with pytest.raises(FileExistsError):
        capacity.execute_budgets(output, run_one)
    assert seen == list(capacity.BUDGETS)
    assert all((Path(stage) / "DONE.json").read_bytes() == content for stage, content in before.items())


def test_full_update_oom_preserves_priming_and_stops_ladder(tmp_path: Path) -> None:
    output = _campaign(tmp_path)
    seen: list[int] = []

    def run_one(budget: int) -> dict[str, Any]:
        seen.append(budget)
        stage = output / f"budget-{budget:05d}"
        capacity.recorded_update(stage, 1, "zero_gradient_optimizer_priming", lambda: {"step": 1})
        if budget == 16384:
            def fail() -> dict[str, Any]:
                raise torch.OutOfMemoryError("private diagnostic payload must stay hashed")
            capacity.recorded_update(stage, 2, "full_four_context_update_with_resident_moments", fail)
        return {"metrics": _metrics()}

    with pytest.raises(torch.OutOfMemoryError):
        capacity.execute_budgets(output, run_one)
    assert seen == [8192, 16384]
    stage = output / "budget-16384"
    assert (stage / "update-01" / "DONE.json").exists()
    assert (stage / "update-02" / "FAILED.json").exists()
    assert capacity.read(stage / "FAILED.json")["out_of_memory"] is True
    assert "private diagnostic" not in (stage / "update-02" / "FAILED.json").read_text()
    assert not (stage / "DONE.json").exists()
    assert not (output / "budget-32768").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("contexts", True), ("questions", 8), ("supervised_tokens", 16),
    ("ce", float("nan")), ("gradient_norm", 0), ("loss", 2.0),
])
def test_partial_nonfinite_or_wrong_loss_cannot_complete(
    tmp_path: Path, field: str, value: Any,
) -> None:
    output = _campaign(tmp_path)
    with pytest.raises((ValueError, FloatingPointError)):
        capacity.execute_budgets(output, lambda _budget: {"metrics": {**_metrics(), field: value}})
    assert (output / "budget-08192" / "FAILED.json").exists()
    assert not (output / "budget-08192" / "DONE.json").exists()
    assert not (output / "budget-16384").exists()


def test_exact_attention_path_and_objective_options_are_preserved() -> None:
    assert capacity.validate_recompute_counters is capacity.predecessor.validate_recompute_counters
    expected = {"wrapper_calls": 2880, "masked_calls": 2560, "delegated_calls": 320,
                "checkpointed_calls": 2560, "kernel_forward_calls": 2560,
                "kernel_recompute_calls": 2560}
    assert capacity.validate_recompute_counters(expected) == expected
    with pytest.raises(ValueError, match="exact full update"):
        capacity.validate_recompute_counters({**expected, "kernel_recompute_calls": 0})
    source = inspect.getsource(capacity.full_update_with_resident_moments)
    for literal in ("mse_weight=0.05", "margin_weight=0.1", "margin=1.0",
                    "gradient_clip=1.0", "use_checkpoint=True"):
        assert literal in source


def test_qualification_replay_uses_old_closure_before_extending_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = _run_args(tmp_path)
    monkeypatch.setattr(capacity.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(capacity.training, "sha", lambda _path: capacity.smoke.MACHINE_SHA256)
    monkeypatch.setattr(capacity.smoke, "verify_leases", lambda _env: {"nine": True})
    monkeypatch.setattr(capacity.smoke, "validate_output", lambda path: path)
    old = {"old.py": {"path": "/campaign/old.py", "sha256": "a" * 64}}
    seen: list[str] = []
    monkeypatch.setattr(capacity.predecessor, "source_index", lambda: old)

    def qualification(path: Path, digest: str, sources: Any) -> dict[str, Any]:
        assert path == args["canonical_qualification_done"]
        assert digest == args["canonical_qualification_done_sha256"]
        assert sources is old
        seen.append("old-qualification")
        return {"admitted": True}

    def extend(sources: Any) -> dict[str, dict[str, str]]:
        assert sources is old and seen == ["old-qualification"]
        seen.append("extended")
        raise RuntimeError("bounded stop before output or model reads")

    monkeypatch.setattr(capacity.predecessor, "verify_canonical_qualification", qualification)
    monkeypatch.setattr(capacity, "source_index", extend)
    with pytest.raises(RuntimeError, match="bounded stop"):
        capacity.run(**args)
    assert seen == ["old-qualification", "extended"]
    assert not args["output"].exists()
