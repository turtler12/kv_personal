from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch

import diagnose_sdpa_checkpoint_v1 as diagnostic


def small_config(*, precision: str = "fp32", query_grad: bool = True, real_heads: bool = False) -> dict[str, Any]:
    return {"prefix_tokens": 7, "query_tokens": 3, "batch": 1,
        "query_heads": 64 if real_heads else 4, "kv_heads": 8 if real_heads else 2,
        "head_dim": 128 if real_heads else 4, "precision": precision,
        "query_requires_grad": query_grad, "seed": 2026101011}


def contains_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(contains_tensor(key) or contains_tensor(child) for key, child in value.items())
    if isinstance(value, (tuple, list)):
        return any(contains_tensor(child) for child in value)
    return False


def test_fixed_prospective_matrix_uses_real_gqa_and_existing_tolerances() -> None:
    cases = diagnostic.configurations()
    assert len(cases) == 8
    assert {(case["prefix_tokens"], case["precision"], case["query_requires_grad"]) for case in cases} == {
        (length, precision, query_grad) for length in (8192, 16384)
        for precision in ("fp32", "bf16") for query_grad in (False, True)}
    assert all((case["query_heads"], case["kv_heads"], case["head_dim"], case["query_tokens"], case["batch"]) == (64, 8, 128, 32, 1) for case in cases)
    assert [case["seed"] for case in cases] == list(range(diagnostic.SEED, diagnostic.SEED + 8))
    assert diagnostic.POLICY["tolerances"]["output"] == diagnostic.admission.TOLERANCES["cache"]
    assert diagnostic.POLICY["tolerances"]["gradient"] == diagnostic.admission.TOLERANCES["gradient"]
    assert diagnostic.POLICY["memory_reduction_required_for_completion"] is False


def test_mask_is_offset_causal_with_every_prefix_visible() -> None:
    mask = diagnostic.mask_for(small_config(), torch.device("cpu"))
    assert mask.shape == (1, 1, 3, 10) and mask.dtype == torch.bool
    assert bool(mask[..., :7].all())
    torch.testing.assert_close(mask[0, 0, :, 7:], torch.ones(3, 3, dtype=torch.bool).tril())


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("query_grad", [False, True])
def test_exact_transformers_function_checkpoint_output_gradients_and_cache_nonmutation(precision: str, query_grad: bool) -> None:
    config = small_config(precision=precision, query_grad=query_grad, real_heads=True)
    result = diagnostic.evaluate(config, device=torch.device("cpu"))
    assert result["comparisons_passed"] is True
    for variant, calls in (("original", 1), ("checkpointed", 2)):
        metadata = result[variant]
        assert metadata["cache_updates"] == 2 and metadata["attention_invocations"] == calls
        assert metadata["cache_geometry_storage_versions_unchanged"] is True
        assert metadata["compact_kv_shape"] == [1, 8, 10, 128]
        assert metadata["query_gradient_present"] is query_grad
        assert metadata["cuda_memory_measured"] is False
        assert metadata["memory"] == dict.fromkeys(("before_attention", "after_forward", "after_backward"))
        assert not contains_tensor(metadata)
    assert result["original"]["input_sha256"] == result["checkpointed"]["input_sha256"]
    assert result["training_admissible"] is False and result["capacity_verified"] is False
    json.dumps(result, allow_nan=False)


def test_saved_tensor_recorder_retains_metadata_without_own_tensor_references() -> None:
    recorder = diagnostic.SavedTensorMetadata()
    tensor = torch.randn(3, 4, requires_grad=True)
    packed = recorder.pack(tensor)
    assert packed.data_ptr() == tensor.data_ptr() and packed.requires_grad is False
    assert not contains_tensor(vars(recorder))
    recorder.pack(tensor.view(4, 3))
    report = recorder.report()
    assert report["unique_storage_count"] == 1 and report["pack_events"] == 2
    assert report["unique_storage_bytes"] == tensor.numel() * tensor.element_size()
    assert torch.equal(recorder.unpack(packed), tensor)


def test_checkpoint_outer_saves_compact_kv_instead_of_expanded_heads() -> None:
    config = small_config(query_grad=True, real_heads=True)
    original = diagnostic.run_variant(config, checkpointed=False, device=torch.device("cpu"))
    recomputed = diagnostic.run_variant(config, checkpointed=True, device=torch.device("cpu"))
    checkpoint_shapes = [record["shape"] for record in recomputed.metadata["saved_tensors"]["events"]]
    assert checkpoint_shapes.count([1, 8, 10, 128]) == 2
    assert [1, 64, 10, 128] not in checkpoint_shapes
    # Backend-specific baseline saves are descriptive, not hardcoded as CUDA behavior on CPU.
    assert original.metadata["saved_tensors"]["pack_events"] > 0


@pytest.mark.parametrize("field,value", [("kv_heads", 3), ("prefix_tokens", 0), ("query_requires_grad", 1), ("precision", "fp16")])
def test_bad_attention_geometry_refuses(field: str, value: Any) -> None:
    config = small_config()
    config[field] = value
    with pytest.raises(ValueError):
        diagnostic.fresh_inputs(config, torch.device("cpu"))


def test_comparison_rejects_missing_small_gradient_by_relative_norm_and_nonfinite() -> None:
    expected = torch.full((2, 3), 1e-8)
    result = diagnostic.comparison(torch.zeros_like(expected), expected, "gradient")
    assert result["elementwise_passed"] is True and result["relative_l2_passed"] is False
    assert result["passed"] is False
    assert diagnostic.comparison(torch.full_like(expected, float("nan")), expected, "gradient")["passed"] is False


def test_partial_variant_metadata_survives_checkpoint_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    original_runner = diagnostic.run_variant
    def failing(config: dict[str, Any], *, checkpointed: bool, device: torch.device) -> diagnostic.Variant:
        if checkpointed:
            raise torch.OutOfMemoryError("fixture after original result")
        return original_runner(config, checkpointed=False, device=device)
    monkeypatch.setattr(diagnostic, "run_variant", failing)
    progress: dict[str, Any] = {}
    with pytest.raises(torch.OutOfMemoryError):
        diagnostic.evaluate(small_config(), device=torch.device("cpu"), progress=progress)
    assert progress["completed_variants"]["original"]["attention_invocations"] == 1
    assert not contains_tensor(progress)


def test_matrix_does_not_cherry_pick_after_numerical_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    def evaluate(config: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        calls.append(config)
        return {"config": config, "comparisons_passed": len(calls) != 3, **diagnostic.FLAGS}
    monkeypatch.setattr(diagnostic, "evaluate", evaluate)
    result = diagnostic.run_matrix(tmp_path, device=torch.device("cpu"), progress={})
    assert len(result) == len(calls) == 8 and sum(value["comparisons_passed"] for value in result) == 7
    assert len(list((tmp_path / "reports").glob("*.json"))) == 8


def test_source_closure_contains_only_pinned_helpers_and_actual_installed_attention() -> None:
    sources = diagnostic.source_index()
    assert set(sources["campaign"]) == set(diagnostic.HELPER_SHA256) | {"diagnose_sdpa_checkpoint_v1.py"}
    assert set(sources["installed_packages"]) == {"transformers/sdpa_attention.py", "transformers/cache_utils.py",
        "torch/checkpoint.py", "torch/checkpoint_wrapper.py", "torch/autograd_graph.py"}
    assert Path(sources["installed_packages"]["torch/checkpoint.py"]["path"]).name == "checkpoint.py"
    for group in sources.values():
        for record in group.values():
            assert diagnostic.sha(Path(record["path"])) == record["sha256"]


def setup_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    output = tmp_path / "new-diagnostic"
    real_sha = diagnostic.sha
    monkeypatch.setattr(diagnostic, "sha", lambda path: diagnostic.admission.MACHINE_SHA256 if path == Path("/etc/machine-id") else real_sha(path))
    monkeypatch.setattr(diagnostic.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(diagnostic.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(diagnostic.torch.cuda, "get_device_name", lambda _i: "A100 fixture")
    monkeypatch.setattr(diagnostic.admission, "verify_leases", lambda _env: {"fixture": "held"})
    monkeypatch.setattr(diagnostic.admission, "validate_output", lambda value: value if not value.exists() else (_ for _ in ()).throw(ValueError("new directory")))
    monkeypatch.setattr(diagnostic, "source_index", lambda: {"campaign": {}, "installed_packages": {}})
    monkeypatch.setattr(diagnostic.training, "verify_runtime_versions", lambda: {"fixture": "pinned runtime"})
    monkeypatch.setattr(diagnostic.training, "configure_numerical_policy", lambda: {"fixture": "numerical"})
    monkeypatch.setattr(diagnostic.sys, "argv", ["diagnostic", "--output", str(output)])
    return output


@pytest.mark.parametrize("failed", [False, True])
def test_cli_complete_product_hashes_or_preserved_failure_without_qualification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
    output = setup_cli(tmp_path, monkeypatch)
    def evaluate(config: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        return {"config": config, "comparisons_passed": not (failed and config == diagnostic.configurations()[2]), **diagnostic.FLAGS}
    monkeypatch.setattr(diagnostic, "evaluate", evaluate)
    if failed:
        with pytest.raises(AssertionError):
            diagnostic.main()
        assert (output / "FAILED.json").is_file() and (output / "PARTIAL.json").is_file() and not (output / "DONE.json").exists()
    else:
        diagnostic.main()
        done = json.loads((output / "DONE.json").read_bytes())
        assert done["status"] == "diagnostic_complete" and done["training_admissible"] is False
        assert done["result_sha256"] == diagnostic.sha(output / "RESULT.json")
        assert done["reservation_sha256"] == diagnostic.sha(output / "RESERVED.json")
        assert len(done["reports_sha256"]) == 8
    assert len(list((output / "reports").glob("*.json"))) == 8
    with pytest.raises(ValueError, match="new directory"):
        diagnostic.main()


def test_missing_leases_refuse_before_output_or_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = setup_cli(tmp_path, monkeypatch)
    monkeypatch.setattr(diagnostic.admission, "verify_leases", lambda _env: (_ for _ in ()).throw(ValueError("missing lease")))
    monkeypatch.setattr(diagnostic.torch.cuda, "device_count", lambda: (_ for _ in ()).throw(AssertionError("CUDA must remain untouched")))
    with pytest.raises(ValueError, match="missing lease"):
        diagnostic.main()
    assert not output.exists()


def test_policy_is_not_mutated_by_variant_execution() -> None:
    before = copy.deepcopy(diagnostic.POLICY)
    diagnostic.evaluate(small_config(), device=torch.device("cpu"))
    assert diagnostic.POLICY == before
