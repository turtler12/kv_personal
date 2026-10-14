from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pytest
import torch

import canonical_qualification_runner_v3 as runner

EVIDENCE = runner.HERE / "remote-evidence-v1"


def paths(base: Path = EVIDENCE) -> tuple[Path, ...]:
    return tuple(base / folder / terminal for folder, terminal in (
        ("numerical-qualification-v1", "FAILED.json"), ("canonical-qualification-v1", "FAILED.json"),
        ("canonical-qualification-v2", "DONE.json"), ("public-capacity-v2", "FAILED.json"),
        ("sdpa-checkpoint-diagnostic-v1", "DONE.json")))


def installed_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only target package hashes are substituted: local Torch is 2.9, target 2.7."""
    actual = runner.attention_diagnostic.source_index()
    target = runner.read(paths()[-1].parent / "RESERVED.json")["sources"]
    monkeypatch.setattr(runner.attention_diagnostic, "source_index", lambda: {
        "campaign": actual["campaign"], "installed_packages": target["installed_packages"]})


def admission(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    installed_fixture(monkeypatch)
    values = paths()
    return runner.load_admission_evidence(values[0], values[1], values[2], values[3], values[4], runner.load_policy())


def test_actual_prior_success_failure_and_attention_graphs_are_recounted(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = runner.load_policy()
    proof = admission(monkeypatch)
    assert len(runner.QUALIFICATION_CONFIGS) == 12
    assert len(runner.source_index(policy)) == 29
    assert len(proof["qualified_v2"]["artifact_sha256"]) == 15
    assert proof["qualified_v2"]["done_sha256"] == "e16e5720ff26e6e4230b5b13bbe1b08a36ee559c975c4a146e19df12ffbea4bd"
    assert len(proof["capacity_v2_failure"]["artifact_sha256"]) == 30
    assert proof["capacity_v2_failure"]["failed_budget"] == 32768
    assert proof["capacity_v2_failure"]["accepted_as_capacity_success"] is False
    assert len(proof["attention_diagnostic"]["artifact_sha256"]) == 11
    assert proof["attention_diagnostic"]["not_mapper_or_capacity_qualification"] is True
    assert policy["qualification"] == runner.qualified.load_policy()["qualification"]
    assert runner.reference_update is runner.qualified.reference_update
    assert "runtime" not in inspect.getsource(runner.reference_update)


@pytest.mark.parametrize("which,mutation", [(2, "report"), (2, "failed"), (3, "completed"), (3, "unattempted"),
                                            (4, "report"), (4, "failed"), (4, "unresolved")])
def test_historical_evidence_mutations_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: int, mutation: str) -> None:
    installed_fixture(monkeypatch)
    selected = list(paths())
    destination = tmp_path / selected[which].parent.name
    shutil.copytree(selected[which].parent, destination)
    selected[which] = destination / selected[which].name
    policy = runner.load_policy()
    if mutation == "report":
        (destination / "reports/configuration-00.json").write_text("{}")
    elif mutation == "failed":
        (destination / "FAILED.json").write_text("{}")
    elif mutation == "completed":
        (destination / "DONE.json").write_text("{}")
    elif mutation == "unattempted":
        (destination / "budget-49152").mkdir()
    else:
        policy["attention_diagnostic"]["done_sha256"] = None
    with pytest.raises(ValueError):
        runner.load_admission_evidence(selected[0], selected[1], selected[2], selected[3], selected[4], policy)


def test_historical_namespace_relocation_preserves_bytes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    installed_fixture(monkeypatch)
    selected = list(paths())
    destination = tmp_path / "relocated-qualified"
    shutil.copytree(selected[2].parent, destination)
    selected[2] = destination / "DONE.json"
    proof = runner.load_admission_evidence(selected[0], selected[1], selected[2], selected[3], selected[4], runner.load_policy())
    assert proof["qualified_v2"]["done_path"] == str(selected[2])
    assert all("canonical-qualification-src-v2" in value["path"] or "/research/" in value["path"]
               for value in proof["qualified_v2"]["source_sha256"].values())


def test_current_source_origin_and_prospective_policy_drift_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = runner.load_policy()
    changed = copy.deepcopy(policy)
    changed["qualification"]["adamw_update_relative_l2_max"] = 0.04
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="policy hash"):
        runner.load_policy(path)
    monkeypatch.setattr(runner.attention, "__file__", str(tmp_path / "attention_recompute_v1.py"))
    with pytest.raises(ValueError, match="origin"):
        runner.source_index(policy)


def test_installed_attention_or_checkpoint_source_drift_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    installed_fixture(monkeypatch)
    sources = runner.attention_diagnostic.source_index()
    sources["installed_packages"]["torch/checkpoint.py"]["sha256"] = "0" * 64
    monkeypatch.setattr(runner.attention_diagnostic, "source_index", lambda: sources)
    with pytest.raises(ValueError, match="installed"):
        runner.load_attention_diagnostic(paths()[-1], runner.load_policy())


def expected_execution(prefixes: list[int]) -> dict[str, Any]:
    registration = runner.attention.register_attention_recompute()
    zero = {key: 0 for key in runner.attention.attention_recompute_counters()}
    traces = [{"question": index, "prefix_tokens": prefixes[index // 8], "suffix_tokens": 3,
        "mask_tokens": prefixes[index // 8] + 3,
        "updates": [{"layer": layer, "before": prefixes[index // 8], "added": 3, "after": prefixes[index // 8] + 3}
                    for layer in range(2)]} for index in range(32)]
    return {"registration": registration, "source_attention_implementation": "sdpa",
        "reference_attention_implementation": "sdpa", "streamed_attention_implementation": runner.attention.ATTENTION_ALIAS,
        "capture_counters": {**zero, "wrapper_calls": 8, "delegated_calls": 8},
        "fresh_full_reference_counters": zero.copy(), "fresh_full_control_counters": zero.copy(),
        "streamed_counters": {**zero, "wrapper_calls": 64, "masked_calls": 64, "checkpointed_calls": 64,
                              "kernel_forward_calls": 64, "kernel_recompute_calls": 64},
        "cache_traces": {key: copy.deepcopy(traces) for key in ("fresh_full_reference", "fresh_full_control", "streamed")}}


@pytest.mark.parametrize("mutation", ["recompute", "mask", "reference", "capture", "cache_replay", "cache_length", "missing_question"])
def test_attention_execution_proof_rejects_missing_or_wrong_path(mutation: str) -> None:
    prefixes = [7, 9, 6, 8]
    value = expected_execution(prefixes)
    runner.validate_attention_execution(value, prefixes)
    if mutation == "recompute":
        value["streamed_counters"]["kernel_recompute_calls"] = 0
    elif mutation == "mask":
        value["registration"]["mask_is_sdpa_mask"] = False
    elif mutation == "reference":
        value["fresh_full_reference_counters"]["wrapper_calls"] = 64
    elif mutation == "capture":
        value["capture_counters"]["checkpointed_calls"] = 1
    elif mutation == "cache_replay":
        value["cache_traces"]["streamed"][0]["updates"].append({"layer": 0, "before": 10, "added": 3, "after": 13})
    elif mutation == "cache_length":
        value["cache_traces"]["streamed"][0]["updates"][0]["after"] += 1
    else:
        value["cache_traces"]["streamed"].pop()
    with pytest.raises(ValueError):
        runner.validate_attention_execution(value, prefixes)


@pytest.mark.parametrize("dtype,chunk", [(torch.float32, 3), (torch.bfloat16, 8)])
def test_real_tiny_qwen_32_question_update_uses_alias_only_in_streamed_backward(dtype: torch.dtype, chunk: int) -> None:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runner.attention.register_attention_recompute()
        with runner.legacy.configured_original(2026101002, [7, 9, 6, 8], chunk):
            source, target = runner.original.tiny_models(cuda=False)
            for model in (source, target):
                for parameter in model.parameters():
                    parameter.data = parameter.data.to(dtype)
            before = runner.legacy.frozen_hashes(source, target)
            runner.attention.reset_attention_recompute_counters()
            captures, checks = runner.compare_captures(source, target)
            capture_counters = runner.attention.attention_recompute_counters()
            assert runner.legacy.capture_checks_pass(checks)
            assert all(value["actual_v3_capture_exercised"] for value in checks)
            groups = runner.original.question_groups()
            variants = {}
            for name, streamed in (("fresh_full_reference", False), ("fresh_full_control", False), ("streamed", True)):
                mapper = runner.original.fresh_mapper(torch.device("cpu"))
                variants[name] = runner.update_variant(mapper, target, captures, groups, streamed=streamed, chunk_tokens=chunk)
                assert target.config._attn_implementation == "sdpa"
            execution = expected_execution([7, 9, 6, 8])
            execution["capture_counters"] = capture_counters
            for name, variant in variants.items():
                execution[name + "_counters"] = variant["attention_counters"]
                execution["cache_traces"][name] = variant["cache_traces"]
            runner.validate_attention_execution(execution, [7, 9, 6, 8])
            comparison = runner.diagnostic.compare_variants(variants["streamed"], variants["fresh_full_reference"])
            assert runner.legacy.global_norm_pass(comparison, runner.load_policy())
            assert runner.legacy.strict_original_pass(runner.diagnostic.compare_variants(variants["fresh_full_control"], variants["fresh_full_reference"]))
            assert runner.legacy.frozen_hashes(source, target) == before
            assert not target._forward_pre_hooks
    finally:
        torch.set_num_threads(old_threads)


def test_alias_and_hook_cleanup_on_exception() -> None:
    runner.attention.register_attention_recompute()
    _, target = runner.original.tiny_models(cuda=False)
    with pytest.raises(RuntimeError, match="fixture"):
        with runner.target_attention(target, runner.attention.ATTENTION_ALIAS), runner.observe_cache_updates(target, []):
            assert target.config._attn_implementation == runner.attention.ATTENTION_ALIAS
            raise RuntimeError("fixture")
    assert target.config._attn_implementation == "sdpa"
    assert not target._forward_pre_hooks


def v3_records() -> list[dict[str, Any]]:
    records = runner.read(paths()[2].parent / "RESULT.json")["matrix"]["records"]
    for record in records:
        for precision in ("fp32", "bf16"):
            value = record[precision]
            for capture in value["capture_checks"]:
                capture.pop("actual_v2_capture_exercised")
                capture["actual_v3_capture_exercised"] = True
            value["attention_execution"] = expected_execution(record["config"]["prefix_tokens"])
    return records


@pytest.mark.parametrize("mutation", ["none", "norm", "capture", "missing", "duplicate", "recompute"])
def test_downstream_raw_gate_recomputes_existing_limits_and_v3_execution(mutation: str) -> None:
    records = v3_records()
    if mutation == "none":
        runner.validate_matrix_records(records, runner.load_policy())
        return
    if mutation == "norm":
        records[4]["bf16"]["streamed_vs_fresh_full"]["adamw_deltas"]["down"]["relative_l2_error"] = 0.030001
    elif mutation == "capture":
        records[0]["fp32"]["capture_checks"][0]["actual_v3_capture_exercised"] = False
    elif mutation == "missing":
        records.pop()
    elif mutation == "duplicate":
        records[-1] = records[0]
    else:
        records[0]["bf16"]["attention_execution"]["streamed_counters"]["kernel_recompute_calls"] = 0
    with pytest.raises(ValueError):
        runner.validate_matrix_records(records, runner.load_policy())


def test_matrix_preserves_failed_seed_and_exercises_all_24_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, saved = [], []
    def evaluate(config: dict[str, Any], _policy: Any, *, fp32: bool) -> dict[str, Any]:
        calls.append((config, fp32))
        return {"capture_checks_passed": True, "cache_checks_passed": True,
            "fresh_full_control_original_strict_passed": True, "streamed_vs_fresh_full_original_strict_passed": True,
            "streamed_vs_fresh_full_global_norm_passed": fp32 or config != runner.QUALIFICATION_CONFIGS[4]}
    monkeypatch.setattr(runner, "evaluate_configuration", evaluate)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    result = runner.evaluate_matrix(runner.load_policy(), lambda name, value: saved.append((name, value)), {})
    assert len(calls) == 24 and len(saved) == 12
    assert result["all_predeclared_configurations_passed"] is False
    assert [index for index, value in enumerate(result["records"]) if not value["passed"]] == [4]


def test_cli_failure_keeps_reports_and_is_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    installed_fixture(monkeypatch)
    output = tmp_path / "new-run"
    monkeypatch.setattr(runner.original, "ROOT", runner.HERE.parents[1])
    monkeypatch.setattr(runner.original, "validate_output", lambda path: path if not path.exists() else (_ for _ in ()).throw(FileExistsError(path)))
    monkeypatch.setattr(runner.original, "verify_leases", lambda _env: {"fixture": "lease"})
    actual_sha = runner.sha
    monkeypatch.setattr(runner, "sha", lambda path: runner.original.MACHINE_SHA256 if path == Path("/etc/machine-id") else actual_sha(path))
    monkeypatch.setattr(runner.training, "verify_runtime_versions", lambda: {"fixture": "runtime"})
    monkeypatch.setattr(runner.training, "configure_numerical_policy", lambda: {"fixture": "numerical"})
    monkeypatch.setattr(runner.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda _i: "A100 fixture")
    monkeypatch.setattr(runner.time, "time", lambda: 1791530000.0)
    def matrix(_policy: Any, emit: Any, progress: Any) -> Any:
        emit("configuration-00", {"fixture": True})
        progress["current_configuration"] = 1
        raise FloatingPointError("fixture only")
    monkeypatch.setattr(runner, "evaluate_matrix", matrix)
    cli = ["runner", "--output", str(output)]
    for flag, path in zip(("--legacy-failed", "--prior-canonical-failed", "--qualified-v2-done", "--capacity-v2-failed", "--attention-diagnostic-done"), paths(), strict=True):
        cli.extend((flag, str(path)))
    monkeypatch.setattr(sys, "argv", cli)
    with pytest.raises(FloatingPointError):
        runner.main()
    assert not (output / "DONE.json").exists()
    assert (output / "reports/configuration-00.json").exists()
    failed = runner.read(output / "FAILED.json")
    assert failed["partial_sha256"] == runner.sha(output / "PARTIAL.json")
    with pytest.raises(FileExistsError):
        runner.main()
