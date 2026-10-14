from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

import gpu_parity_diagnostic as diagnostic


def test_failed_elementwise_comparison_still_reports_full_vector_diagnostics() -> None:
    reference = torch.ones(1024, dtype=torch.float64)
    actual = reference.clone()
    reference[0] = 0.0
    actual[0] = 1e-5
    report = diagnostic.comparison(actual, reference, "gradient")
    assert report["elementwise_passed"] is False and report["relative_l2_passed"] is True
    assert report["original_thresholds_passed"] is False
    assert report["mismatched_elements"] == 1 and report["near_zero_reference_mismatches"] == 1
    assert report["relative_l2_error"] < 1e-6 and report["cosine_similarity"] > 0.999999
    assert report["max_abs_error"] == 1e-5
    assert report["tolerance"] == diagnostic.original.TOLERANCES["gradient"]
    json.dumps(report, allow_nan=False)


def test_relative_l2_failure_is_preserved_even_if_elementwise_test_passes() -> None:
    reference = torch.zeros(4)
    actual = torch.full_like(reference, 1e-7)
    report = diagnostic.comparison(actual, reference, "gradient")
    assert report["elementwise_passed"] is True and report["relative_l2_passed"] is False
    assert report["original_thresholds_passed"] is False and report["cosine_similarity"] is None
    json.dumps(report, allow_nan=False)


def test_nonfinite_metrics_are_counted_without_exporting_nan() -> None:
    report = diagnostic.comparison(torch.tensor([float("nan"), float("inf")]), torch.ones(2), "gradient")
    assert report["left_nonfinite"] == 2 and report["finite"] is False
    assert report["original_thresholds_passed"] is False
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="shapes"):
        diagnostic.comparison(torch.zeros(2), torch.zeros(3), "gradient")


def test_supplemental_layer_checks_do_not_change_original_pass_criterion() -> None:
    yes, no = {"original_thresholds_passed": True}, {"original_thresholds_passed": False}
    record = {"metrics": {"ce": yes}, "clipped_gradients": {"down": yes},
              "adamw_deltas": {"up": yes}, "gradient_by_layer": {"down": [no]}}
    assert diagnostic.original_checks_passed(record) is True
    record["clipped_gradients"] = {"down": no}
    assert diagnostic.original_checks_passed(record) is False


def test_real_cpu_full_references_streamed_mse_and_adamw_match_without_admission(monkeypatch) -> None:
    from transformers import PreTrainedModel

    def forbidden(*_args, **_kwargs):
        raise AssertionError("diagnostic must not load checkpoint weights")

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", forbidden)
    thresholds = copy.deepcopy(diagnostic.original.TOLERANCES)
    reports: dict[str, dict[str, Any]] = {}
    progress = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source, target = diagnostic.original.tiny_models(cuda=False)
        result = diagnostic.diagnose(source, target, require_cuda=False, progress=progress,
                                     emit=lambda name, report: reports.__setitem__(name, report))
    finally:
        torch.set_num_threads(threads)
    assert len(result["recipes"]) == 6 and len(result["comparisons"]) == 7
    assert len(reports) == 15
    assert result["unchanged_original_comparison_passed"] is True
    assert result["fresh_full_comparison_passed"] is True
    assert result["parity_accepted"] is False and result["capacity_verified"] is False
    assert result["cuda_sharding_verified"] is False
    assert (result["contexts"], result["questions"], result["supervised_tokens"]) == (4, 32, 64)
    assert result["frozen_models_sha256_before"] == result["frozen_models_sha256_after"]
    assert result["frozen_model_gradients_absent"] is True
    assert diagnostic.original.TOLERANCES == thresholds
    assert len({json.dumps(reports[name]["initial_mapper_sha256"], sort_keys=True)
                for name in result["recipes"]}) == 1
    for comparisons in result["comparisons"].values():
        for record in comparisons["clipped_gradients"].values():
            assert record["relative_l2_error"] < 1e-4
        assert diagnostic.original_checks_passed(comparisons)
    mse = result["normalized_mse_only"]
    assert mse["streamed_mean"] == pytest.approx(mse["full_mean"], rel=1e-6)
    assert all(record["relative_l2_error"] < 1e-5 for record in mse["unclipped_gradients"].values())
    json.dumps(result, allow_nan=False)


def test_original_smoke_is_pinned_without_edit_or_numerical_policy_override() -> None:
    sources = diagnostic.source_index()
    assert sources["gpu_parity_smoke.py"]["sha256"] == diagnostic.ORIGINAL_SMOKE_SHA256
    assert {"gpu_parity_diagnostic.py", "run_training.py", "long_context_runtime.py"} <= set(sources)
    assert all(diagnostic.original.sha(Path(value["path"])) == value["sha256"] for value in sources.values())


def test_cli_failure_preserves_safe_partial_reports_and_exclusive_attempt(monkeypatch, tmp_path: Path) -> None:
    output = tmp_path / "diagnostic"
    source = tmp_path / "gpu_parity_diagnostic.py"
    source.write_text("synthetic fixture")
    sources = {source.name: {"path": str(source), "sha256": diagnostic.original.sha(source)}}
    original_sha = diagnostic.original.sha

    def sha(path):
        return diagnostic.original.MACHINE_SHA256 if path == Path("/etc/machine-id") else original_sha(path)

    monkeypatch.setattr(diagnostic.original, "sha", sha)
    monkeypatch.setattr(diagnostic.original, "ROOT", tmp_path)
    monkeypatch.setattr(diagnostic.original, "verify_leases", lambda _environment: {"fixture": True})
    monkeypatch.setattr(diagnostic.original, "validate_output", lambda path: path)
    monkeypatch.setattr(diagnostic, "source_index", lambda: sources)
    monkeypatch.setattr(diagnostic.training, "verify_runtime_versions", lambda: {"fixture": True})
    monkeypatch.setattr(diagnostic.training, "configure_numerical_policy", lambda: {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _index: "A100 fixture")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _index: None)
    monkeypatch.setattr(diagnostic.original, "tiny_models", lambda **_kwargs: (None, None))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def fail(_source, _target, *, require_cuda, progress, emit):
        assert require_cuda
        report = {"gradient_norm": 0.5}
        progress.update(stage="after_first_variant", first_variant=report)
        emit("first_variant", report)
        raise RuntimeError("do not export this private-looking exception detail")

    monkeypatch.setattr(diagnostic, "diagnose", fail)
    monkeypatch.setattr(sys, "argv", ["diagnostic", "--output", str(output)])
    with pytest.raises(RuntimeError):
        diagnostic.main()
    failure = json.loads((output / "FAILED.json").read_bytes())
    partial = json.loads((output / "PARTIAL.json").read_bytes())
    assert failure["partial_sha256"] == original_sha(output / "PARTIAL.json")
    assert partial["progress"]["first_variant"]["gradient_norm"] == 0.5
    assert (output / "reports" / "first_variant.json").is_file()
    assert "do not export" not in (output / "FAILED.json").read_text()
    assert not (output / "DONE.json").exists()
    before = {path.relative_to(output): path.read_bytes() for path in output.rglob("*.json")}
    with pytest.raises(FileExistsError):
        diagnostic.main()
    assert before == {path.relative_to(output): path.read_bytes() for path in output.rglob("*.json")}
