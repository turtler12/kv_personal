from __future__ import annotations

import ast
import copy
import inspect
import json
from pathlib import Path
import shutil
from typing import Any

import pytest
import torch

import canonical_qualification_runner_v2 as runner
from test_long_context_runtime import ToyReceiver, _capture, _mapper as unfrozen_mapper, _questions
from test_numerical_qualification_runner import leaf


def _mapper() -> Any:
    mapper = unfrozen_mapper()
    runner.canonical_mapper.configure_residual_only(mapper)
    return mapper


def test_policy_source_and_actual_failed_legacy_evidence_are_bound() -> None:
    policy = runner.load_policy()
    assert len(runner.legacy.matrix(policy)) == 12
    assert policy["canonical_block"]["tokens"] == 1024
    assert policy["qualification"]["gradient_relative_l2_max"] == 0.02
    assert policy["qualification"]["adamw_update_relative_l2_max"] == 0.03
    sources = runner.source_index(policy)
    assert {"canonical_mapper.py", "long_context_runtime_v2.py", "canonical_qualification_runner.py", "canonical_qualification_runner_v2.py",
            "numerical_qualification_runner.py", "gpu_parity_diagnostic.py", "gpu_parity_smoke.py",
            "streamed_mapper.py", "long_context_runtime.py", "run_training.py", "NUMERICAL-METHOD-v2.md"} <= set(sources)
    path = runner.HERE / "remote-evidence-v1/numerical-qualification-v1/FAILED.json"
    proof = runner.load_legacy_failure(path, policy)
    assert proof["failed_configuration_indices"] == [4, 5] and proof["passed_configurations"] == 10
    assert proof["accepted_for_training_or_capacity"] is False and len(proof["artifact_sha256"]) == 15


@pytest.mark.parametrize("mutation", ["report", "partial", "done", "symlink", "outcome"])
def test_legacy_failures_cannot_be_rewritten_or_admitted(tmp_path: Path, mutation: str) -> None:
    original = runner.HERE / "remote-evidence-v1/numerical-qualification-v1"
    folder = tmp_path / "legacy"
    shutil.copytree(original, folder)
    policy = runner.load_policy()
    if mutation == "report":
        (folder / "reports/configuration-04.json").write_text("{}")
    elif mutation == "partial":
        (folder / "PARTIAL.json").write_text("{}")
    elif mutation == "done":
        (folder / "DONE.json").write_text("{}")
    elif mutation == "symlink":
        path = folder / "reports/configuration-00.json"
        path.unlink()
        path.symlink_to(original / "reports/configuration-00.json")
    elif mutation == "outcome":
        policy["legacy_failure"]["expected_failed_configurations"] = []
    with pytest.raises(ValueError):
        runner.load_legacy_failure(folder / "FAILED.json", policy)


def test_prospective_policy_changes_and_source_rebinding_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = runner.load_policy()
    policy["qualification"]["adamw_update_relative_l2_max"] = 0.09
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="policy hash"):
        runner.load_policy(path)
    policy = runner.load_policy()
    monkeypatch.setattr(runner.canonical_mapper, "CANONICAL_TOKEN_BLOCK", 512)
    with pytest.raises(ValueError, match="block differs"):
        runner.source_index(policy)


@pytest.mark.parametrize("tokens", [1, 7, 1023, 1024, 1025, 1031])
def test_independent_reference_matches_formula_and_unpadded_gradients(tokens: int) -> None:
    mapper = _mapper()
    reference_mapper = copy.deepcopy(mapper)
    capture = _capture(tokens, 7)
    actual = runner.reference_prediction(mapper, capture["source"])
    expected = reference_mapper(capture["source"].float())
    assert actual.shape == expected.shape == (2, tokens, 8)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for name in ("down", "up"):
        torch.testing.assert_close(getattr(mapper, name).grad, getattr(reference_mapper, name).grad, rtol=1e-5, atol=1e-7)
    assert all(parameter.grad is None for name, parameter in mapper.named_parameters() if name not in {"down", "up"})


def test_reference_never_calls_production_prediction_or_cache_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("independent reference called production prediction/cache code")
    monkeypatch.setattr(runner.canonical_mapper, "predict_layer_chunk", forbidden)
    monkeypatch.setattr(runner.canonical_mapper, "iter_layer_chunks", forbidden)
    monkeypatch.setattr(runner.runtime, "build_mapped_cache_chunked", forbidden)
    mapper = _mapper()
    result = runner.reference_prediction(mapper, _capture(1027, 5)["source"])
    assert result.shape == (2, 1027, 8)
    code = ast.parse(inspect.getsource(runner.reference_prediction))
    assert not {"canonical_mapper", "runtime", "mapper.forward"} & {
        node.id for node in ast.walk(code) if isinstance(node, ast.Name)}


@pytest.mark.parametrize("chunk", [3, 8])
def test_full_independent_objective_matches_canonical_streamed_32_question_update(chunk: int) -> None:
    torch.manual_seed(123)
    target = ToyReceiver()
    before = {name: value.clone() for name, value in target.state_dict().items()}
    left, right = _mapper(), _mapper()
    captures = [_capture(tokens, 20 + index) for index, tokens in enumerate((7, 9, 6, 8))]
    groups = [_questions(index) for index in range(4)]
    reference = runner.update_variant(left, target, captures, groups, streamed=False, chunk_tokens=chunk)
    actual = runner.update_variant(right, target, captures, groups, streamed=True, chunk_tokens=chunk)
    comparison = runner.diagnostic.compare_variants(actual, reference)
    assert runner.legacy.strict_original_pass(comparison)
    assert runner.legacy.global_norm_pass(comparison, runner.load_policy())
    assert len(target.last_logits_requests) == 64
    assert all(torch.equal(value, before[name]) for name, value in target.state_dict().items())
    assert reference["frozen_mapper_state_unchanged"] is True and actual["frozen_mapper_state_unchanged"] is True
    for name in ("down", "up"):
        assert torch.isfinite(actual["gradients"][name]).all()


@pytest.mark.parametrize("chunk", [3, 8])
def test_actual_cache_comparison_uses_both_layers_all_four_contexts(chunk: int) -> None:
    captures = [_capture(tokens, 1 + index) for index, tokens in enumerate((7, 9, 6, 8))]
    reports, dtypes = runner.compare_cache_paths(_mapper(), ToyReceiver(), captures, chunk)
    assert runner.cache_checks_pass(reports)
    assert dtypes["uses_actual_canonical_cache_builder"] is True
    for report in reports:
        assert set(report["layers"]) == {"0", "1"}
        assert all(value["exact_equal"] for layer in report["layers"].values() for value in layer.values())
    reports[0]["layers"].pop("1")
    assert runner.cache_checks_pass(reports) is False


def test_reference_refuses_missing_questions_or_wrong_eos_before_step() -> None:
    mapper, target = _mapper(), ToyReceiver()
    captures = [_capture(3, index) for index in range(4)]
    groups = [_questions(index) for index in range(4)]
    optimizer = runner.original.RecordingAdamW([mapper.down, mapper.up], **runner.original.OPTIMIZER)
    groups[0].pop()
    with pytest.raises(ValueError, match="thirty-two"):
        runner.reference_update(mapper, target, captures, groups, optimizer)
    groups = [_questions(index) for index in range(4)]
    groups[0][0].labels[0, -1] = 2
    with pytest.raises(ValueError, match="answer/EOS"):
        runner.reference_update(mapper, target, captures, groups, optimizer)
    assert not optimizer.state


def precision_flags(config: dict[str, Any], *, fp32: bool, fail: bool = False) -> dict[str, Any]:
    return {"config": config, "precision": "fp32" if fp32 else "bf16",
            "capture_checks_passed": True, "cache_checks_passed": True,
            "fresh_full_control_original_strict_passed": True,
            "streamed_vs_fresh_full_original_strict_passed": True,
            "streamed_vs_fresh_full_global_norm_passed": not fail}


def test_complete_matrix_keeps_failed_configurations_and_never_selects_favorable_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = runner.load_policy()
    calls, saved = [], []
    def evaluate(config: dict[str, Any], _policy: dict[str, Any], *, fp32: bool) -> dict[str, Any]:
        calls.append((config, fp32))
        return precision_flags(config, fp32=fp32, fail=not fp32 and config == runner.legacy.matrix(policy)[4])
    monkeypatch.setattr(runner, "evaluate_configuration", evaluate)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    progress: dict[str, Any] = {}
    result = runner.evaluate_matrix(policy, lambda name, value: saved.append((name, value)), progress)
    assert len(calls) == 24 and len(saved) == 12 and len(progress["completed_configurations"]) == 12
    assert result["all_predeclared_configurations_passed"] is False
    assert [index for index, record in enumerate(result["records"]) if not record["passed"]] == [4]


def test_raw_global_bounds_and_strict_cache_flags_are_not_relaxed() -> None:
    policy = runner.load_policy()
    comparison = {"metrics": {key: leaf("metrics") for key in runner.legacy.EXPECTED_OBJECTIVE_METRICS},
                  "clipped_gradients": {key: leaf("gradient", relative=0.02) for key in ("down", "up")},
                  "adamw_deltas": {key: leaf("update", relative=0.03) for key in ("down", "up")}}
    assert runner.legacy.global_norm_pass(comparison, policy)
    comparison["adamw_deltas"]["up"]["relative_l2_error"] = 0.030001
    assert runner.legacy.global_norm_pass(comparison, policy) is False
    reports = [{"context": index, "layers": {str(layer): {kind: leaf("cache") for kind in ("key", "value")}
               for layer in range(2)}} for index in range(4)]
    assert runner.cache_checks_pass(reports)
    reports[0]["layers"]["0"]["key"]["relative_l2_error"] = 0.006
    assert runner.cache_checks_pass(reports) is False


def test_cli_failure_is_exclusive_preserves_reports_and_never_writes_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = runner.load_policy()
    sources = runner.source_index(policy)
    output = tmp_path / "new-proof"
    monkeypatch.setattr(runner.original, "ROOT", runner.HERE.parents[1])
    monkeypatch.setattr(runner.original, "validate_output", lambda path: path if not path.exists() else (_ for _ in ()).throw(FileExistsError(path)))
    monkeypatch.setattr(runner.original, "verify_leases", lambda _env: {"fixture": "lease"})
    actual_sha = runner.sha
    monkeypatch.setattr(runner, "sha", lambda path: runner.original.MACHINE_SHA256 if path == Path("/etc/machine-id") else actual_sha(path))
    monkeypatch.setattr(runner.training, "verify_runtime_versions", lambda: {"fixture": "runtime"})
    monkeypatch.setattr(runner.training, "configure_numerical_policy", lambda: {"fixture": "numerical"})
    monkeypatch.setattr(runner.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda _index: "A100 test fixture")
    monkeypatch.setattr(runner, "source_index", lambda _policy: sources)
    def matrix(_policy: dict[str, Any], emit: Any, progress: dict[str, Any]) -> dict[str, Any]:
        emit("configuration-00", {"passed": True, "synthetic_test_fixture": True})
        progress["current_configuration"] = 1
        raise FloatingPointError("test failure details hashed only")
    monkeypatch.setattr(runner, "evaluate_matrix", matrix)
    legacy_path = runner.HERE / "remote-evidence-v1/numerical-qualification-v1/FAILED.json"
    monkeypatch.setattr(sys_module := runner.sys, "argv", ["canonical", "--output", str(output), "--legacy-failed", str(legacy_path),
        "--prior-canonical-failed", str(runner.HERE / "remote-evidence-v1/canonical-qualification-v1/FAILED.json")])
    with pytest.raises(FloatingPointError):
        runner.main()
    assert (output / "reports/configuration-00.json").is_file()
    assert runner.read(output / "FAILED.json")["partial_sha256"] == actual_sha(output / "PARTIAL.json")
    assert runner.read(output / "FAILED.json")["error_type"] == "FloatingPointError"
    assert not (output / "DONE.json").exists() and "test failure details" not in (output / "FAILED.json").read_text()
    assert sys_module.argv[0] == "canonical" and policy["configuration_count"] == 12
    with pytest.raises(FileExistsError):
        runner.main()


def test_policy_preserves_same_matrix_and_bounds_and_binds_complete_failed_v1() -> None:
    policy = runner.load_policy()
    prior_policy = runner.prior.load_policy()
    for key in ("configuration_count", "seeds", "prefix_sets", "chunk_tokens", "canonical_block", "qualification", "objective"):
        if key in prior_policy:
            assert policy[key] == prior_policy[key]
    old = runner.load_legacy_failure(runner.HERE / "remote-evidence-v1/numerical-qualification-v1/FAILED.json", policy)
    evidence = runner.load_prior_canonical_failure(runner.HERE / "remote-evidence-v1/canonical-qualification-v1/FAILED.json", policy, old)
    assert evidence["failed_configuration_indices"] == [4, 5] and evidence["passed_configurations"] == 10
    assert len(evidence["artifact_sha256"]) == 15 and evidence["accepted_for_training_or_capacity"] is False
    assert policy["reference_subgradient"]["production_runtime_or_objective_changed"] is False


@pytest.mark.parametrize("mutation", ["report", "partial", "done", "symlink", "outcomes"])
def test_prior_canonical_failed_evidence_is_immutable(tmp_path: Path, mutation: str) -> None:
    original = runner.HERE / "remote-evidence-v1/canonical-qualification-v1"
    folder = tmp_path / "prior"
    shutil.copytree(original, folder)
    policy = runner.load_policy()
    old = runner.load_legacy_failure(runner.HERE / "remote-evidence-v1/numerical-qualification-v1/FAILED.json", policy)
    if mutation == "report":
        (folder / "reports/configuration-04.json").write_text("{}")
    elif mutation == "partial":
        (folder / "PARTIAL.json").write_text("{}")
    elif mutation == "done":
        (folder / "DONE.json").write_text("{}")
    elif mutation == "symlink":
        path = folder / "reports/configuration-00.json"
        path.unlink()
        path.symlink_to(original / "reports/configuration-00.json")
    else:
        policy["prior_canonical_failure"]["expected_failed_configurations"] = []
    with pytest.raises(ValueError):
        runner.load_prior_canonical_failure(folder / "FAILED.json", policy, old)


def test_reference_delta_is_only_historical_indexed_max_operation() -> None:
    previous = ast.parse(inspect.getsource(runner.prior.reference_update))
    current = ast.parse(inspect.getsource(runner.reference_update))
    changed = 0
    class RestoreScalar(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            nonlocal changed
            self.generic_visit(node)
            if (node.attr == "values" and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "max"):
                assert len(node.value.keywords) == 1 and node.value.keywords[0].arg == "dim"
                assert ast.literal_eval(node.value.keywords[0].value) == -1
                node.value.keywords.clear()
                changed += 1
                return node.value
            return node
    restored = RestoreScalar().visit(current)
    assert changed == 1 and ast.dump(restored) == ast.dump(previous)


def test_tied_full_objective_matches_streamed_gradient_and_exposes_scalar_reference_defect() -> None:
    from types import SimpleNamespace
    class TiedReceiver(ToyReceiver):
        def forward(self, *, input_ids: torch.Tensor, past_key_values: Any = None, logits_to_keep: int, **_kwargs: Any) -> Any:
            scalar = torch.stack([key.float().mean() + value.float().mean()
                                  for key, value in runner.original.cache_module.pairs(past_key_values)]).sum()
            # Exactly tied forward logits, distinct candidate derivatives through real mapped K/V.
            coefficients: Any = self.coefficients
            logits = (scalar - scalar.detach()) * coefficients.view(1, 1, -1)
            logits = logits.expand(1, logits_to_keep, -1)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)
    target = TiedReceiver()
    captures = [_capture(tokens, 200 + index) for index, tokens in enumerate((3, 4, 5, 6))]
    groups: Any = [_questions(index) for index in range(4)]
    template = _mapper()
    variants = [copy.deepcopy(template) for _ in range(3)]
    optimizers = [runner.original.RecordingAdamW([mapper.down, mapper.up], **runner.original.OPTIMIZER) for mapper in variants]
    reference = runner.reference_update(variants[0], target, captures, groups, optimizers[0])
    streamed = runner.runtime.streamed_four_context_update(variants[1], target, captures, groups, optimizers[1],
        token_chunk_size=3, mse_weight=.05, margin_weight=.1, margin=1., gradient_clip=1., use_checkpoint=True)
    old = runner.prior.reference_update(variants[2], target, captures, groups, optimizers[2])
    assert reference["ce"] == old["ce"] == streamed.ce
    assert reference["hinge"] == old["hinge"] == streamed.hinge
    differences = []
    for name in ("down", "up"):
        actual, expected = getattr(variants[1], name), getattr(variants[0], name)
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        differences.append(float((getattr(variants[2], name).grad - expected.grad).abs().max()))
    assert max(differences) > 1e-4
