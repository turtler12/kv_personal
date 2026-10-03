from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SPEC = importlib.util.spec_from_file_location("source_rms_parity_diagnostic", HERE / "parity_diagnostic.py")
assert SPEC is not None and SPEC.loader is not None
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def _native(rows: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    generator = torch.Generator().manual_seed(2026100214)
    raw = torch.randn(36, rows, 8, 128, generator=generator).half()
    gamma = torch.linspace(0.5, 1.5, 128).repeat(36, 1).half()
    epsilon = 1e-6
    inverse = torch.rsqrt(raw.float().square().mean(-1) + epsilon)
    post = (raw.float() * inverse[..., None]).half() * gamma[:, None, None, :]
    return raw, gamma, post, epsilon


def test_layer_metrics_preserves_observed_reference_order() -> None:
    reference = torch.full((36, 2, 8, 128), 2.0)
    observed = reference.clone()
    observed[4, 0, 0, 0] = 2.1
    forward = diagnostic.layer_metrics(observed, reference, torch)
    reverse = diagnostic.layer_metrics(reference, observed, torch)
    assert forward["layers"][4]["reference_rms"] == 2.0
    assert reverse["layers"][4]["reference_rms"] != 2.0
    assert forward["layers"][4]["maximum_absolute_error"] == pytest.approx(0.1)
    assert forward["layers"][4]["passed"] is False
    assert forward["failing_layers"] == [4]


def test_restoration_evidence_localizes_historical_error() -> None:
    raw, gamma, post, epsilon = _native()
    value = torch.randn(36, 3, 1024, generator=torch.Generator().manual_seed(44))
    fresh = torch.cat((post.float().reshape(36, 3, 1024), value), dim=-1)
    saved = fresh.clone()
    saved[9, 0, 0] += 0.1
    evidence = diagnostic.restoration_evidence(
        fresh,
        saved,
        SimpleNamespace(pre_key=raw, post_key=post, gamma=gamma, epsilon=epsilon),
        torch,
    )
    assert evidence["native_fp16_formula_hook_post_key"]["passed"] is True
    assert evidence["hook_post_times_rms_raw_gamma"]["passed"] is True
    assert evidence["fresh_historical_key"]["failing_layers"] == [9]
    assert evidence["historical_times_rms_raw_gamma"]["failing_layers"] == [9]
    assert evidence["fresh_derotated_times_rms_raw_gamma"]["passed"] is True
    assert evidence["interpretation_is_descriptive_only"] is True
    assert "classification" not in evidence


def test_original_protocol_and_failure_bindings_are_exact(tmp_path: Path) -> None:
    protocol_source = STUDY / "protocol-gh200-v1.json"
    failure_source = STUDY / "retrieved-v1/gh200/run-v1/FAILED.json"
    protocol = tmp_path / "protocol.json"
    failure = tmp_path / "FAILED.json"
    protocol.write_bytes(protocol_source.read_bytes())
    failure.write_bytes(failure_source.read_bytes())
    validated, failed = diagnostic.validate_original_evidence(
        protocol,
        diagnostic.ORIGINAL_PROTOCOL_SHA256,
        failure,
        diagnostic.sha256(failure),
    )
    assert validated["timeout_seconds"] == 900
    assert failed["error_type"] == "SourceRMSProbeError"

    changed = json.loads(protocol.read_text())
    changed["timeout_seconds"] = 901
    protocol.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="original protocol binding changed"):
        diagnostic.validate_original_evidence(
            protocol,
            diagnostic.ORIGINAL_PROTOCOL_SHA256,
            failure,
            diagnostic.sha256(failure),
        )


def test_run_contract_is_one_case_without_fit_target_or_classification() -> None:
    source = (HERE / "parity_diagnostic.py").read_text()
    assert "case = cases[0]" in source
    assert '"cases_run": 1' in source
    assert '"fits_performed": False' in source
    assert '"target_model_loaded": False' in source
    assert "fit_evaluate" not in source
    assert '"classification"' not in source
    assert source.count('driver._resource(protocol, torch, "') == 2
