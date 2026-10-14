from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest
import torch

import run_public_capacity_v3 as capacity
from test_prepare_cases import Tokenizer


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


def _campaign(tmp_path: Path) -> Path:
    output = tmp_path / "capacity-v3"
    output.mkdir()
    capacity.smoke.write_new(output / "RESERVED.json", {"status": "reserved"})
    return output


def _resolved_source_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = capacity.training.sha(Path(capacity.qualification.__file__))
    monkeypatch.setattr(capacity, "QUALIFICATION_RUNNER_SHA256", runner)


def test_v3_namespace_five_budgets_and_attention_method_are_fixed() -> None:
    assert capacity.SCHEMA == "long-context-public-capacity/v3"
    assert capacity.QUALIFICATION_SCHEMA == "long-context-canonical-qualification/v3"
    assert capacity.BUDGETS == (8192, 16384, 32768, 49152, 65536)
    assert capacity.CANONICAL_QUALIFICATION_DONE_SHA256 == "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
    assert capacity.implementation.__name__ == "long_context_runtime_v3"
    assert capacity.CANONICAL_METHOD["target_attention"].endswith(
        "sdpa_recompute_kv_forward"
    )
    assert capacity.CANONICAL_METHOD["checkpoint_boundary"] == (
        "attention-interface-after-cache-update"
    )
    assert capacity.CAPACITY_ONLY["attention_recompute_enabled"] is True
    assert capacity.CAPACITY_ONLY["scientific_quality_result"] is False


def test_source_closure_is_exact_and_contains_v3_runtime_and_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _resolved_source_pins(monkeypatch)
    sources = capacity.source_index()
    required = {
        "run_public_capacity_v2.py",
        "run_public_capacity_v3.py",
        "canonical_qualification_runner_v3.py",
        "canonical_qualification_policy_v3.json",
        "canonical_mapper.py",
        "long_context_runtime_v3.py",
        "attention_recompute_v1.py",
    }
    assert required <= set(sources)
    for value in sources.values():
        assert capacity.training.sha(Path(value["path"])) == value["sha256"]


def test_unresolved_runner_and_done_pins_fail_before_evidence_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(capacity, "CANONICAL_QUALIFICATION_DONE_SHA256", None)
    monkeypatch.setattr(capacity, "QUALIFICATION_RUNNER_SHA256", None)
    with pytest.raises(ValueError, match="runner source pin is unresolved"):
        capacity.source_index()

    monkeypatch.setattr(capacity, "source_index", lambda: (_ for _ in ()).throw(
        AssertionError("must not read sources before the DONE pin")
    ))
    with pytest.raises(ValueError, match="DONE pin is unresolved"):
        capacity.verify_canonical_qualification(Path("/absent/DONE.json"), "a" * 64, {})


def test_exact_full_update_attention_counter_product_is_accepted() -> None:
    expected_checkpointed = 4 * 8 * 80
    expected_delegated = 4 * 80
    counters = {
        "wrapper_calls": expected_checkpointed + expected_delegated,
        "masked_calls": expected_checkpointed,
        "delegated_calls": expected_delegated,
        "checkpointed_calls": expected_checkpointed,
        "kernel_forward_calls": expected_checkpointed,
        "kernel_recompute_calls": expected_checkpointed,
    }
    assert capacity.validate_recompute_counters(counters) == counters


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("wrapper_calls", 2879),
        ("delegated_calls", 319),
        ("checkpointed_calls", 2559),
        ("kernel_forward_calls", 2559),
        ("kernel_recompute_calls", 2559),
        ("masked_calls", 2559),
        ("masked_calls", 2881),
    ],
)
def test_partial_or_nonrecomputed_attention_product_is_rejected(
    field: str, value: int
) -> None:
    counters = {
        "wrapper_calls": 2880,
        "masked_calls": 2560,
        "delegated_calls": 320,
        "checkpointed_calls": 2560,
        "kernel_forward_calls": 2560,
        "kernel_recompute_calls": 2560,
    }
    counters[field] = value
    with pytest.raises(ValueError, match="exact full update"):
        capacity.validate_recompute_counters(counters)


def test_ascending_once_only_capacity_receipts_cover_all_five_budgets(
    tmp_path: Path,
) -> None:
    output = _campaign(tmp_path)
    seen: list[int] = []

    def run_one(budget: int) -> dict[str, Any]:
        seen.append(budget)
        return {"metrics": _metrics(), "attention_recompute_counters": {}}

    completed = capacity.execute_budgets(output, run_one)
    assert seen == list(capacity.BUDGETS)
    assert [item["budget"] for item in completed] == list(capacity.BUDGETS)
    for item in completed:
        folder = output / f"budget-{item['budget']:05d}"
        done = capacity.read(folder / "DONE.json")
        assert done["result_sha256"] == capacity.training.sha(folder / "RESULT.json")
        assert capacity.read(folder / "RESULT.json")["schema_version"] == capacity.SCHEMA


def test_public_scripted_geometry_remains_four_contexts_eight_questions() -> None:
    tokenizer = Tokenizer()
    base = capacity.scripted_base(tokenizer)
    contexts = capacity.cases_helper._extend_training_base(
        base,
        1024,
        0,
        tokenizer,
        tokenizer,
        source_capacity=2048,
        target_capacity=1024,
    )
    report = capacity.safe_geometry(contexts, 1024)
    assert report["contexts"] == 4
    assert report["questions"] == 32
    assert report["supervised_tokens"] == 64
    serialized = json.dumps(report)
    assert base["prefix"] not in serialized
    assert '"input_ids"' not in serialized and '"answer"' not in serialized


def test_random_mapper_initializer_uses_runtime_v3_canonical_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapper = capacity.smoke.mapper_module.CacheTranslator(3, 4, 2, 4, rank=2)
    actual = capacity.implementation.configure_residual_only
    seen: list[Any] = []

    def configure(subject: Any) -> None:
        seen.append(subject)
        actual(subject)

    monkeypatch.setattr(capacity.implementation, "configure_residual_only", configure)
    report = capacity.initialize_random_mapper(mapper)
    assert seen == [mapper]
    assert {name for name, value in mapper.named_parameters() if value.requires_grad} == {
        "down",
        "up",
    }
    assert bool((mapper.up != 0).any())
    assert report["parent_checkpoint_loaded"] is False
    assert all(parameter.grad is None for parameter in mapper.parameters())


def test_capture_dispatches_v3_without_touching_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from test_long_context_runtime import ToyReceiver

    class CharacterTokenizer:
        def __call__(self, text: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "input_ids": list(range(len(text))),
                "offset_mapping": [(index, index + 1) for index in range(len(text))],
            }

    runtime = SimpleNamespace(source=ToyReceiver(), target=ToyReceiver())
    marker = {"source": torch.zeros(2, 3, 8), "target": torch.zeros(2, 3, 8)}
    calls: list[Any] = []
    frozen_v2_capture = capacity.predecessor.implementation.capture_training_pair_cpu

    def capture(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        calls.append((args, kwargs))
        return marker

    monkeypatch.setattr(capacity.implementation, "capture_training_pair_cpu", capture)
    result = capacity.capture_case(
        runtime,
        CharacterTokenizer(),
        CharacterTokenizer(),
        {"prefix": "abc"},
        token_chunk_size=1024,
    )
    assert result is marker and len(calls) == 1
    assert calls[0][1] == {"token_chunk_size": 1024}
    assert capacity.predecessor.implementation.capture_training_pair_cpu is frozen_v2_capture


def test_actual_v3_four_context_backward_uses_resident_adamw_moments() -> None:
    from test_long_context_runtime import ToyReceiver, _capture, _mapper, _questions

    mapper = _mapper()
    capacity.qualification.runtime.configure_residual_only(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    capacity.prime_optimizer(optimizer, mapper)
    resident = capacity.moment_storages(optimizer, mapper)
    captures = [
        _capture(tokens, 1201 + index)
        for index, tokens in enumerate((3, 4, 5, 6))
    ]
    groups: Any = [_questions(index) for index in range(4)]
    result = capacity.full_update_with_resident_moments(
        mapper, ToyReceiver(), captures, groups, optimizer, resident
    )
    assert result["metrics"]["contexts"] == 4
    assert result["metrics"]["questions"] == 32
    assert result["metrics"]["supervised_tokens"] == 64
    assert result["optimizer_state_before"]["parameters"]["down"]["step"] == 1
    assert result["optimizer_state_after"]["parameters"]["down"]["step"] == 2
    assert capacity.moment_storages(optimizer, mapper) == resident


def test_capacity_run_records_live_recompute_policy_and_counters() -> None:
    source = inspect.getsource(capacity.run)
    reset = source.index("reset_attention_recompute_counters()")
    update = source.index("full_update_with_resident_moments", reset)
    snapshot = source.index("attention_recompute_counters()", update)
    assert reset < update < snapshot
    assert '"attention_recompute_counters": recompute_counters' in source
    assert '"attention_recompute_policy": attention_recompute.attention_recompute_policy()' in source


def test_capacity_cli_exposes_only_v3_qualification_admission() -> None:
    assert set(inspect.signature(capacity.run).parameters) == {
        "output",
        "public_manifest",
        "source_model",
        "target_model",
        "canonical_qualification_done",
        "canonical_qualification_done_sha256",
    }
    assert not hasattr(capacity, "verify_tiny_parity")
    assert not hasattr(capacity, "verify_numerical_qualification")


def test_prerequisite_reload_uses_recorded_host_paths_not_source_bundle_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = {
        "legacy_failure": {"failed_path": "/home/ubuntu/evidence/legacy/FAILED.json"},
        "prior_canonical_failure": {
            "failed_path": "/home/ubuntu/evidence/prior/FAILED.json"
        },
        "qualified_v2": {"done_path": "/home/ubuntu/evidence/v2/DONE.json"},
        "capacity_v2_failure": {
            "failed_path": "/home/ubuntu/evidence/capacity/FAILED.json"
        },
        "attention_diagnostic": {
            "done_path": "/home/ubuntu/evidence/attention/DONE.json"
        },
    }
    seen: list[Any] = []

    def load(*args: Any) -> dict[str, Any]:
        seen.extend(args)
        return {"verified": True}

    monkeypatch.setattr(capacity.qualification, "load_admission_evidence", load)
    policy = {"policy": True}
    assert capacity.reload_qualification_admission(recorded, policy) == {
        "verified": True
    }
    assert seen[:-1] == [
        Path("/home/ubuntu/evidence/legacy/FAILED.json"),
        Path("/home/ubuntu/evidence/prior/FAILED.json"),
        Path("/home/ubuntu/evidence/v2/DONE.json"),
        Path("/home/ubuntu/evidence/capacity/FAILED.json"),
        Path("/home/ubuntu/evidence/attention/DONE.json"),
    ]
    assert seen[-1] is policy
    assert all(not path.is_relative_to(capacity.qualification.HERE) for path in seen[:-1])


@pytest.mark.parametrize(
    "mutation",
    ["python", "packages", "cuda", "shape"],
)
def test_qualification_runtime_gate_rejects_wrong_record(
    mutation: str,
) -> None:
    runtime: Any = {
        "python": "3.10.12",
        "packages": dict(capacity.training.RUNTIME_VERSIONS),
        "cuda_initialized": False,
    }
    if mutation == "python":
        runtime["python"] = "3.11.12"
    elif mutation == "packages":
        runtime["packages"]["torch"] = "2.7.1"
    elif mutation == "cuda":
        runtime["cuda_initialized"] = True
    else:
        runtime["extra"] = False
    with pytest.raises(ValueError, match="recorded runtime|recorded Python"):
        capacity.validate_qualification_runtime(runtime)


def test_qualification_runtime_and_frozen_reference_are_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = {
        "python": "3.10.12",
        "packages": dict(capacity.training.RUNTIME_VERSIONS),
        "cuda_initialized": False,
    }
    assert capacity.validate_qualification_runtime(runtime) == runtime
    _resolved_source_pins(monkeypatch)
    sources = capacity.qualification.source_index(capacity.qualification.load_policy())
    assert capacity.validate_qualification_reference(
        sources, capacity.QUALIFICATION_REFERENCE_SHA256
    ) == capacity.QUALIFICATION_REFERENCE_SHA256
    with pytest.raises(ValueError, match="frozen v2 reference"):
        capacity.validate_qualification_reference(sources, "0" * 64)


def test_prerequisite_reload_rejects_relative_or_missing_recorded_paths() -> None:
    complete = {
        "legacy_failure": {"failed_path": "/x/FAILED.json"},
        "prior_canonical_failure": {"failed_path": "/y/FAILED.json"},
        "qualified_v2": {"done_path": "/z/DONE.json"},
        "capacity_v2_failure": {"failed_path": "/a/FAILED.json"},
        "attention_diagnostic": {"done_path": "/b/DONE.json"},
    }
    for section, field in (
        ("legacy_failure", "failed_path"),
        ("prior_canonical_failure", "failed_path"),
        ("qualified_v2", "done_path"),
        ("capacity_v2_failure", "failed_path"),
        ("attention_diagnostic", "done_path"),
    ):
        invalid = {key: dict(value) for key, value in complete.items()}
        invalid[section][field] = "relative/evidence.json"
        with pytest.raises(ValueError, match="recorded path"):
            capacity.reload_qualification_admission(invalid, {})
