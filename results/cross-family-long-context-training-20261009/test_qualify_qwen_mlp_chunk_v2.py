"""Tiny CPU operation probes and fail-closed qualification orchestration tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

import qualify_qwen_mlp_chunk_v2 as qualification
import qualify_qwen_mlp_chunk_v1 as failed_v1


CPU_MAP = {name: "cpu" for name in qualification.DEVICE_MAP}
SMALL = {**qualification.DIMENSIONS, "hidden_size": 16, "intermediate_size": 24,
         "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 31}


@pytest.fixture(autouse=True)
def few_threads():
    previous = torch.get_num_threads()
    previous_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    yield
    torch.set_num_threads(previous)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous_reduction


def test_fixed_prospective_matrix_and_unchanged_thresholds() -> None:
    matrix = qualification.configurations()
    assert len(matrix) == 8
    assert {(item["precision"], item["length"]) for item in matrix} == {
        (precision, length) for precision in ("fp32", "bf16") for length in (1023, 1024, 1025, 2053)}
    assert len({item["seed"] for item in matrix}) == 8
    assert qualification.POLICY["chunk_tokens"] == 1024
    assert qualification.POLICY["bf16_reduced_precision_reduction"] is False
    assert qualification.DIMENSIONS["hidden_size"] // qualification.DIMENSIONS["num_attention_heads"] == 128
    assert qualification.POLICY["position_offset"] > 0
    assert qualification.POLICY["masked_prefix_tokens"] > 0
    assert qualification.POLICY["tolerances"] == {
        key: qualification.admission.TOLERANCES[key] for key in ("cache", "logits", "metrics", "gradient")}
    assert qualification.FLAGS["training_admissible"] is False
    assert qualification.FLAGS["full_training_objective_qualified"] is False
    assert qualification.FLAGS["public_model_capacity_verified"] is False
    assert qualification.FLAGS["tolerance_relaxation"] is False
    assert qualification.configurations() == failed_v1.configurations()
    assert qualification.DIMENSIONS == failed_v1.DIMENSIONS
    assert qualification.DEVICE_MAP == failed_v1.DEVICE_MAP
    assert qualification.POLICY["tolerances"] == failed_v1.POLICY["tolerances"]
    assert qualification.CHUNK_SOURCE_SHA256 == failed_v1.CHUNK_SOURCE_SHA256


def test_bf16_reduction_policy_is_set_before_cuda_and_enforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qualification.torch.cuda, "is_initialized", lambda: False)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    receipt = qualification.configure_bf16_reduction_policy()
    assert receipt == {"before": True, "after": False}
    qualification.require_bf16_reduction_policy()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    with pytest.raises(ValueError, match="policy changed"):
        qualification.require_bf16_reduction_policy()


def _failed_v1_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    reports = tmp_path / "v1/reports"
    reports.mkdir(parents=True)
    hashes = {}
    for index in range(8):
        path = reports / f"configuration-{index:02d}.json"
        path.write_text(json.dumps({"schema_version": "long-context-qwen-mlp-chunk-qualification/v1",
                                    "config": {"index": index}, "comparisons_passed": index != 7}))
        hashes[path.name] = qualification.sha(path)
    result = {"schema_version": "long-context-qwen-mlp-chunk-qualification/v1",
              "comparisons_passed": False, "reports_sha256": hashes}
    (tmp_path / "v1/RESULT.json").write_text(json.dumps(result))
    (tmp_path / "v1/PARTIAL.json").write_text(json.dumps({"status": "partial"}))
    failed = {"schema_version": "long-context-qwen-mlp-chunk-qualification/v1", "status": "failed",
              "error_type": "AssertionError", "result_sha256": qualification.sha(tmp_path / "v1/RESULT.json"),
              "partial_sha256": qualification.sha(tmp_path / "v1/PARTIAL.json")}
    path = tmp_path / "v1/FAILED.json"
    path.write_text(json.dumps(failed))
    monkeypatch.setattr(qualification, "FAILED_V1_SHA256", qualification.sha(path))
    return path


def test_failed_v1_receipt_and_all_raw_reports_are_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = _failed_v1_fixture(tmp_path, monkeypatch)
    proof = qualification.verify_failed_v1(failed)
    assert proof["configurations"] == 8
    assert len(proof["reports_sha256"]) == 8
    (failed.parent / "reports/configuration-07.json").write_text("{}")
    with pytest.raises(ValueError, match="report hash"):
        qualification.verify_failed_v1(failed)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("length", [1023, 1024, 1025, 2053])
def test_real_tiny_qwen_state_mask_rope_cache_and_input_gradient(precision: str, length: int) -> None:
    report = qualification.evaluate({"length": length, "precision": precision, "seed": 101},
                                    device_map=CPU_MAP, dimensions=SMALL)
    assert report["comparisons_passed"] is True
    assert len(report["comparisons"]["cache"]) == 2
    assert report["comparisons"]["input_gradient"]["reference_l2_norm"] > 0
    assert report["native"]["model_state_sha256"] == report["chunked"]["model_state_sha256"]
    assert report["native"]["input_sha256"] == report["chunked"]["input_sha256"]
    assert report["chunked"]["frozen_model_state_unchanged"] is True
    assert report["chunked"]["frozen_parameter_gradients_absent"] is True
    assert report["chunked"]["cuda_memory_measured"] is False
    assert report["chunked"]["actual_execution_devices"] == {
        "model.layers.0.mlp": ["cpu", "cpu"], "model.layers.1.mlp": ["cpu", "cpu"], "lm_head": ["cpu", "cpu"]}
    assert all(pair == [[1, 1, length, 8], [1, 1, length, 8]] for pair in report["native"]["cache_shapes"])
    # The delivered report contains only hashes/metadata and scalar error statistics.
    json.dumps(report, allow_nan=False)
    assert "embeddings" in report["native"]["input_sha256"]
    assert all(isinstance(value, str) and len(value) == 64 for value in report["native"]["input_sha256"].values())


def test_noop_or_wrong_gradient_branch_counters_are_rejected() -> None:
    expected = {"calls": 2, "delegated_short_calls": 0, "chunked_no_grad_calls": 0,
                "chunked_grad_calls": 2, "original_forward_calls": 6, "tokens": 4106,
                "max_sequence_tokens": 2053}
    qualification.validate_chunk_counters(expected, length=2053, layers=2, grad=True)
    for key, value in (("original_forward_calls", 2), ("chunked_grad_calls", 0), ("tokens", 4104)):
        with pytest.raises(ValueError, match="counters"):
            qualification.validate_chunk_counters({**expected, key: value}, length=2053, layers=2, grad=True)


def test_actual_1024_boundary_with_cpu_tiny_dimensions() -> None:
    report = qualification.evaluate({"length": 1025, "precision": "fp32", "seed": 102},
                                    device_map=CPU_MAP, dimensions=SMALL)
    assert report["comparisons_passed"] is True
    assert report["comparisons"]["no_grad_logits"]["shape"] == [1, 1025, 31]


def test_comparison_keeps_strict_elementwise_and_l2_failures_without_throwing() -> None:
    reference = torch.tensor([1e-8, 1.0])
    wrong = torch.tensor([1e-5, 1.0])
    check = qualification.comparison(wrong, reference, "gradient")
    assert check["elementwise_passed"] is False
    assert check["relative_l2_passed"] is True
    assert check["mismatched_elements"] == 1 and check["passed"] is False
    missing = qualification.comparison(torch.zeros(10), torch.full((10,), 1e-8), "gradient")
    assert missing["elementwise_passed"] is True
    assert missing["relative_l2_passed"] is False and missing["passed"] is False
    assert missing["relative_l2_error"] == 1.0


@pytest.mark.parametrize("actual,reference", [(torch.tensor([float("nan")]), torch.ones(1)),
                                               (torch.ones(1), torch.tensor([float("inf")]))])
def test_nonfinite_metrics_fail_without_invalid_json(actual: torch.Tensor, reference: torch.Tensor) -> None:
    check = qualification.comparison(actual, reference, "logits")
    assert check["finite"] is False and check["passed"] is False
    json.dumps(check, allow_nan=False)


@pytest.mark.parametrize("actual,reference", [(torch.empty(0), torch.empty(0)),
                                               (torch.ones(1), torch.ones(2)),
                                               (torch.ones(1), torch.ones(1, dtype=torch.bfloat16))])
def test_empty_mismatched_shape_and_dtype_refuse(actual: torch.Tensor, reference: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="shape/dtype/empty"):
        qualification.comparison(actual, reference, "logits")


def test_matrix_preserves_all_eight_reports_after_numerical_failure(tmp_path: Path) -> None:
    seen = []
    def evaluate(config, *, progress):
        seen.append(config)
        return {"config": config, "comparisons_passed": len(seen) != 1,
                "comparisons": {"error_l2_norm": 123.0 if len(seen) == 1 else 0.0}}
    progress: dict[str, Any] = {}
    records = qualification.run_matrix(tmp_path, progress, evaluator=evaluate)
    assert seen == qualification.configurations()
    assert len(records) == 8 and records[0]["comparisons_passed"] is False
    assert len(list((tmp_path / "reports").iterdir())) == 8
    assert progress["completed_configurations"][0]["comparisons_passed"] is False


def test_matrix_runtime_failure_keeps_completed_reports(tmp_path: Path) -> None:
    seen = []
    def evaluate(config, *, progress):
        seen.append(config)
        if len(seen) == 3:
            raise RuntimeError("synthetic runtime error")
        return {"config": config, "comparisons_passed": True}
    progress: dict[str, Any] = {}
    with pytest.raises(RuntimeError):
        qualification.run_matrix(tmp_path, progress, evaluator=evaluate)
    assert len(list((tmp_path / "reports").iterdir())) == 2
    assert len(progress["completed_configurations"]) == 2
    assert progress["configuration"] == 2


def test_unresolved_implementation_pin_refuses_before_source_reads(monkeypatch) -> None:
    monkeypatch.setattr(qualification, "CHUNK_SOURCE_SHA256", None)
    monkeypatch.setattr(qualification.admission, "source_index", lambda: pytest.fail("source reads before pin"))
    with pytest.raises(ValueError, match="source pin is unresolved"):
        qualification.source_index()


def mock_admission(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    monkeypatch.setattr(qualification.torch.cuda, "is_initialized", lambda: False)
    real_sha = qualification.sha
    monkeypatch.setattr(qualification, "sha", lambda path: qualification.admission.MACHINE_SHA256
                        if path == Path("/etc/machine-id") else real_sha(path))
    monkeypatch.setattr(qualification.admission, "ROOT", tmp_path)
    monkeypatch.setattr(qualification.admission, "validate_output", lambda output: output)
    leases = {"campaign": {"inode": 123}, "gpus": {str(i): {"inode": i} for i in range(8)}}
    monkeypatch.setattr(qualification.admission, "verify_leases", lambda env: leases)
    monkeypatch.setattr(qualification, "source_index", lambda: {"campaign": {}, "installed_packages": {}})
    monkeypatch.setattr(qualification, "verify_failed_v1", lambda path: {"failed_sha256": "a" * 64})
    monkeypatch.setattr(qualification.training, "verify_runtime_versions", lambda: {"cpu_only_mock": True})
    monkeypatch.setattr(qualification.training, "configure_numerical_policy", lambda: {"cpu_only_mock": True})
    monkeypatch.setattr(qualification.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(qualification.torch.cuda, "get_device_name", lambda index: "NVIDIA A100 mock")
    for key, value in {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                       "USE_TF": "0", "USE_FLAX": "0"}.items():
        monkeypatch.setenv(key, value)
    return leases


def test_outer_failure_retains_result_all_reports_and_hashed_error(tmp_path: Path, monkeypatch) -> None:
    mock_admission(tmp_path, monkeypatch)
    actual_matrix = qualification.run_matrix
    def evaluator(config, *, progress):
        return {"config": config, "comparisons_passed": False, "comparisons": {"mismatched_elements": 1}}
    monkeypatch.setattr(qualification, "run_matrix", lambda output, progress: actual_matrix(output, progress, evaluator=evaluator))
    output = tmp_path / "failed"
    with pytest.raises(AssertionError, match="predeclared"):
        qualification.run(output, tmp_path / "FAILED.json")
    result = json.loads((output / "RESULT.json").read_bytes())
    failed = json.loads((output / "FAILED.json").read_bytes())
    assert len(result["records"]) == len(result["reports_sha256"]) == 8
    assert failed["result_sha256"] == qualification.sha(output / "RESULT.json")
    assert failed["partial_sha256"] == qualification.sha(output / "PARTIAL.json")
    assert "error" not in failed and "error_sha256" in failed
    assert not (output / "DONE.json").exists()
    with pytest.raises(FileExistsError):
        qualification.run(output, tmp_path / "FAILED.json")


def test_outer_success_requires_source_and_lease_stability(tmp_path: Path, monkeypatch) -> None:
    leases = mock_admission(tmp_path, monkeypatch)
    actual_matrix = qualification.run_matrix
    def evaluator(config, *, progress):
        return {"config": config, "comparisons_passed": True}
    monkeypatch.setattr(qualification, "run_matrix", lambda output, progress: actual_matrix(output, progress, evaluator=evaluator))
    output = tmp_path / "success"
    done = qualification.run(output, tmp_path / "FAILED.json")
    assert done["status"] == "tiny_mlp_operation_qualified" and done["configurations"] == 8
    assert done["result_sha256"] == qualification.sha(output / "RESULT.json")
    assert done["training_admissible"] is False
    assert done["bf16_reduced_precision_reduction_after"] is False
    result = json.loads((output / "RESULT.json").read_bytes())
    assert result["numerical_policy"]["bf16_reduced_precision_reduction"]["after"] is False
    calls = 0
    def changed(env):
        nonlocal calls
        calls += 1
        return leases if calls == 1 else {"campaign": {}, "gpus": {}}
    monkeypatch.setattr(qualification.admission, "verify_leases", changed)
    with pytest.raises(ValueError, match="source, lease, or failed-v1"):
        qualification.run(tmp_path / "changed", tmp_path / "FAILED.json")
    assert not (tmp_path / "changed/DONE.json").exists()


def test_wrong_host_or_runtime_refuses_before_cuda_or_output(tmp_path: Path, monkeypatch) -> None:
    mock_admission(tmp_path, monkeypatch)
    monkeypatch.setattr(qualification, "sha", lambda path: "0" * 64)
    monkeypatch.setattr(qualification.torch.cuda, "device_count", lambda: pytest.fail("CUDA before host admission"))
    with pytest.raises(ValueError, match="original A100"):
        qualification.run(tmp_path / "host", tmp_path / "FAILED.json")
    assert not (tmp_path / "host").exists()
    mock_admission(tmp_path, monkeypatch)
    def wrong_versions():
        raise RuntimeError("wrong versions")
    monkeypatch.setattr(qualification.training, "verify_runtime_versions", wrong_versions)
    monkeypatch.setattr(qualification.torch.cuda, "device_count", lambda: pytest.fail("CUDA before runtime admission"))
    with pytest.raises(RuntimeError, match="wrong versions"):
        qualification.run(tmp_path / "runtime", tmp_path / "FAILED.json")
    assert not (tmp_path / "runtime").exists()
