from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("prekey_parity_diagnostic", HERE / "parity_diagnostic.py")
assert SPEC is not None and SPEC.loader is not None
diagnostic = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diagnostic
SPEC.loader.exec_module(diagnostic)


class Norm(torch.nn.Module):
    calls: list[tuple[int, ...]] = []

    def __init__(self, gamma: torch.Tensor, epsilon: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(gamma.clone())
        self.variance_epsilon = epsilon

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        type(self).calls.append(tuple(value.shape))
        dtype = value.dtype
        value32 = value.float()
        variance = value32.pow(2).mean(-1, keepdim=True)
        normalized = value32 * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * normalized.to(dtype)


def test_layer_metrics_preserve_hashes_bitwise_and_frozen_thresholds() -> None:
    reference = torch.ones(36, 2, 8, 128, dtype=torch.float16)
    observed = reference.clone()
    observed[2, 0, 0, 0] += 0.02
    result = diagnostic.layer_metrics(observed, reference, torch)
    assert result["nrmse_limit"] == 0.002
    assert result["maximum_absolute_over_reference_rms_limit"] == 0.01
    assert result["layers"][0]["bit_identical"] is True
    assert result["layers"][2]["bit_identical"] is False
    assert result["layers"][2]["observed_sha256"] != result["layers"][2]["reference_sha256"]
    assert result["failing_layers"] == [2]


def test_formula_evidence_replays_actual_module_without_targets_or_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    generator = torch.Generator().manual_seed(31)
    pre = torch.randn(36, 2, 8, 128, generator=generator).half()
    gamma = torch.randn(36, 128, generator=generator).half()
    modules = [Norm(gamma[layer], 1e-6).half() for layer in range(36)]
    with torch.no_grad():
        post = torch.stack([modules[layer](pre[layer]).cpu() for layer in range(36)])
    Norm.calls.clear()
    captured = SimpleNamespace(pre_key=pre, post_key=post, gamma=gamma, epsilon=1e-6)
    result = diagnostic.formula_evidence(captured, modules, torch)
    assert result["installed_module_vs_hook"]["passed"] is True
    assert result["gpu_formula_vs_installed_module"]["passed"] is True
    assert result["thresholds_changed"] is False
    assert result["interpretation_is_descriptive_only"] is True
    assert "classification" not in result
    assert len(Norm.calls) == 72
    assert set(Norm.calls) == {(1, 2, 8, 128)}
    assert result["shapes"]["native_hook_input_per_layer"] == [1, 2, 8, 128]
    assert result["layout"]["batch_dimension_restored"] is True


def test_parent_binding_rejects_wrong_protocol_before_validation(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    failure = tmp_path / "FAILED.json"
    protocol.write_text("{}\n")
    failure.write_text("{}\n")
    with pytest.raises(ValueError, match="parent protocol changed"):
        diagnostic.validate_parent(
            SimpleNamespace(), protocol, "0" * 64, failure, diagnostic.sha256(failure)
        )


def test_plan_has_exact_one_case_no_fit_boundary() -> None:
    text = (HERE / "PLAN.md").read_text()
    assert "exactly the third frozen TRAIN case" in text
    assert "no\ntarget sample/model load" in text
    assert "feature fit, scoring, or classification" in text
    assert diagnostic.CASE_ID == "wikitext-train-635bd8c8432dfb031abedebf"
