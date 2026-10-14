from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

import gpu_mapper_crossing as crossing


def test_difference_reports_bf16_locations_and_preserves_failed_threshold() -> None:
    reference = torch.ones(2, 8, dtype=torch.bfloat16)
    actual = reference.clone()
    actual[1, 3] = 1.5
    value = crossing.difference(actual, reference, "cache")
    assert value["exactly_changed_elements"] == 1
    assert value["first_changed_coordinates"] == [[1, 3]]
    assert value["original_thresholds_passed"] is False
    assert value["left_dtype"] == "torch.bfloat16"
    assert "values" not in value and "tensor" not in value
    assert len(value["all_changed_coordinates_sha256"]) == 64
    json.dumps(value, allow_nan=False)


def test_exact_same_fp32_prediction_old_and_sliced_new_bf16_conversion_and_vjp() -> None:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, target = crossing.original.tiny_models(cuda=False)
        for parameter in target.parameters():
            parameter.data = parameter.data.bfloat16()
        torch.manual_seed(27)
        a = torch.randn(2, 7, 256, requires_grad=True)
        b = a.detach().clone().requires_grad_(True)
        old = crossing.original.cache_module.build_cache_from_content(a, target)
        new = crossing.sliced_new_converter(b, target)
        for old_pair, new_pair in zip(crossing.original.mapper_module.pairs(old), crossing.original.mapper_module.pairs(new), strict=True):
            assert all(torch.equal(x, y) for x, y in zip(old_pair, new_pair, strict=True))
            weights = [torch.randn_like(x.float()) for x in old_pair]
            torch.stack([(x.float() * weight).sum() for x, weight in zip(old_pair, weights, strict=True)]).sum().backward(retain_graph=True)
            torch.stack([(x.float() * weight).sum() for x, weight in zip(new_pair, weights, strict=True)]).sum().backward(retain_graph=True)
        assert a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-6, atol=1e-6)
    finally:
        torch.set_num_threads(threads)


def test_complete_real_cpu_crossing_five_variants_and_no_admission(monkeypatch) -> None:
    from transformers import PreTrainedModel

    def no_weights(*_args, **_kwargs):
        raise AssertionError("crossing must use random tiny public architectures only")

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", no_weights)
    initial_thresholds = copy.deepcopy(crossing.original.TOLERANCES)
    reports: dict[str, dict[str, Any]] = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source, target = crossing.original.tiny_models(cuda=False)
        result = crossing.crossing(source, target, require_cuda=False, progress={},
                                  emit=lambda key, value: reports.__setitem__(key, value))
    finally:
        torch.set_num_threads(threads)
    assert len(result["recipes"]) == 5 and len(result["gradient_crossing"]) == 6
    assert len(reports) == 8
    assert result["mse_weight"] == 0.0
    assert (result["contexts"], result["questions_per_variant"], result["supervised_tokens_per_variant"]) == (4, 32, 64)
    assert result["parity_accepted"] is False and result["capacity_verified"] is False
    assert result["frozen_models_sha256_before"] == result["frozen_models_sha256_after"]
    assert result["frozen_model_gradients_absent"] is True
    assert crossing.original.TOLERANCES == initial_thresholds
    for context in result["forward_crossing"]:
        same_input = context["bf16_cache"]["B_full_new__versus__A_full_old"]
        assert all(record["exactly_changed_elements"] == 0 for layer in same_input.values() for record in layer.values())
    for comparisons in result["gradient_crossing"].values():
        assert all(record["original_thresholds_passed"] for record in comparisons["clipped_gradients"].values())
        assert comparisons["logits"]["original_thresholds_passed"]
    for values in result["variant_metrics"].values():
        assert values["loss"] == pytest.approx(values["ce"] + 0.1 * values["hinge"])
    json.dumps(result, allow_nan=False)


def test_serial_ce_hinge_gradient_matches_original_after_independent_mse_subtraction() -> None:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source, target = crossing.original.tiny_models(cuda=False)
        captures, _ = crossing.original.compare_captures(source, target)
        groups = crossing.original.question_groups()
        mapper = crossing.original.fresh_mapper(torch.device("cpu"))
        actual = crossing.serial_receiver_gradients(mapper, target, captures, groups, "A_full_old")
        reference = crossing.original.fresh_mapper(torch.device("cpu"))
        optimizer = crossing.original.RecordingAdamW([reference.down, reference.up], **crossing.original.OPTIMIZER)
        expected = crossing.original.reference_update(reference, target, captures, groups, optimizer)
        mse = crossing.diagnostics.mse_gradients(captures, torch.device("cpu"), streamed=False)
        assert expected["gradient_norm"] < 1.0 and actual["metrics"]["gradient_norm"] < 1.0
        for index, name in enumerate(("down", "up")):
            receiver_only = optimizer.recorded_gradients[index] - mse["gradients"][name]
            torch.testing.assert_close(actual["gradients"][name], receiver_only, atol=2e-8, rtol=1e-4)
        assert actual["metrics"]["ce"] == expected["ce"]
        assert actual["metrics"]["hinge"] == expected["hinge"]
    finally:
        torch.set_num_threads(threads)


def test_frozen_source_and_threshold_pins_are_unchanged() -> None:
    sources = crossing.source_index()
    assert sources["gpu_parity_diagnostic.py"]["sha256"] == crossing.DIAGNOSTIC_SOURCE_SHA256
    assert sources["gpu_parity_smoke.py"]["sha256"] == crossing.diagnostics.ORIGINAL_SMOKE_SHA256
    assert "gpu_mapper_crossing.py" in sources
    assert all(crossing.original.sha(Path(value["path"])) == value["sha256"] for value in sources.values())


def test_cli_preserves_partial_metadata_and_refuses_reuse(monkeypatch, tmp_path: Path) -> None:
    output = tmp_path / "crossing"
    file = tmp_path / "gpu_mapper_crossing.py"
    file.write_text("CPU fixture")
    sources = {file.name: {"path": str(file), "sha256": crossing.original.sha(file)}}
    original_sha = crossing.original.sha

    def sha(path):
        return crossing.original.MACHINE_SHA256 if path == Path("/etc/machine-id") else original_sha(path)

    monkeypatch.setattr(crossing.original, "sha", sha)
    monkeypatch.setattr(crossing.original, "ROOT", tmp_path)
    monkeypatch.setattr(crossing.original, "verify_leases", lambda _environment: {"fixture": True})
    monkeypatch.setattr(crossing.original, "validate_output", lambda path: path)
    monkeypatch.setattr(crossing, "source_index", lambda: sources)
    monkeypatch.setattr(crossing.diagnostics.training, "verify_runtime_versions", lambda: {})
    monkeypatch.setattr(crossing.diagnostics.training, "configure_numerical_policy", lambda: {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _index: "A100 fixture")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _index: None)
    monkeypatch.setattr(crossing.original, "tiny_models", lambda **_kwargs: (None, None))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def fail(_source, _target, *, require_cuda, progress, emit):
        assert require_cuda
        record = {"max_abs_error": 0.005}
        progress.update(stage="gradient_B", forward_crossing=record)
        emit("forward_crossing", record)
        raise RuntimeError("sensitive-looking detail must remain hashed")

    monkeypatch.setattr(crossing, "crossing", fail)
    monkeypatch.setattr(sys, "argv", ["crossing", "--output", str(output)])
    with pytest.raises(RuntimeError):
        crossing.main()
    partial = json.loads((output / "PARTIAL.json").read_bytes())
    failure = json.loads((output / "FAILED.json").read_bytes())
    assert partial["progress"]["forward_crossing"]["max_abs_error"] == 0.005
    assert failure["partial_sha256"] == original_sha(output / "PARTIAL.json")
    assert "sensitive-looking" not in (output / "FAILED.json").read_text()
    assert (output / "reports" / "forward_crossing.json").is_file()
    assert not (output / "DONE.json").exists()
    before = (output / "RESERVED.json").read_bytes()
    with pytest.raises(FileExistsError):
        crossing.main()
    assert (output / "RESERVED.json").read_bytes() == before
