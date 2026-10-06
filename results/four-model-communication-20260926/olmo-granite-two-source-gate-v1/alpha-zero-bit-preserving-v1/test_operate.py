from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location(
        "alpha_zero_operator", ROOT / "operate.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_binds_diagnostic_and_rejects_stale_plan():
    m = load()
    names = {
        "driver": "diagnostic_phase.py",
        "launcher": "launch_diagnostic.py",
        "collector": "collect_diagnostic.py",
        "code_review": "code-review-v1.json",
        "plan": "PLAN.md",
        "plan_approval": "plan-review-v1.json",
        "identity_failure": "identity-failure-evidence-v1.json",
        "cleanup_failure": "cleanup-failure-evidence-v1.json",
        "cleanup_amendment": "CLEANUP-AMENDMENT.md",
        "bit_preservation_amendment": "BIT-PRESERVATION-AMENDMENT.md",
        "bit_preservation_approval": "bit-preservation-plan-review-v1.json",
        "exact_zero_gate": "exact_zero_gate.py",
        "prior_diagnostic_result": "prior-diagnostic-result.json",
        "prior_diagnostic_closure": "prior-diagnostic-closure.json",
        "prior_diagnostic_acceptance": "prior-diagnostic-acceptance.json",
        "prior_control": "prior-control.json",
        "prior_treatment": "prior-treatment.json",
    }
    files = {name: {"sha256": str(i) * 64} for i, name in enumerate(names.values())}
    review = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_ALPHA_ZERO_DIAGNOSTIC_RUN",
        "approved": True,
        "config_sha256": "c",
        "manifest_sha256": "m",
        "archive_sha256": "a",
        **{key + "_sha256": files[name]["sha256"] for key, name in names.items()},
        **m.FLAGS,
    }
    m.validate_review(review, "c", "m", "a", files)
    for delta in (
        {"route_qualified": True},
        {"plan_sha256": "old"},
        {"plan_approval_sha256": "old"},
        {"identity_failure_sha256": "old"},
        {"cleanup_failure_sha256": "old"},
        {"cleanup_amendment_sha256": "old"},
        {"bit_preservation_amendment_sha256": "old"},
        {"bit_preservation_approval_sha256": "old"},
        {"exact_zero_gate_sha256": "old"},
        {"prior_diagnostic_result_sha256": "old"},
        {"extra": 1},
    ):
        with pytest.raises(ValueError, match="readiness"):
            m.validate_review(dict(review, **delta), "c", "m", "a", files)


def test_cpu_preflight_rejects_work_or_gpu_before_launch():
    m = load()
    receipt = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-cpu-validation/v1",
        "config_sha256": "c",
        "cpu_validation_passed": True,
        "case_id": "wikitext-train-c0ab49320a3fd6cb02adf251",
        "forward_backward_passes": 2,
        "optimizer_steps": 0,
        "source_dtype": "torch.float32",
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "torch_imported": True,
        "cuda_initialized": False,
        **m.FLAGS,
    }
    versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    base = SimpleNamespace(
        REMOTE_PYTHON="python",
        _remote_command=lambda *_a, **_kw: SimpleNamespace(stdout=json.dumps(receipt)),
        _remote_python=lambda *_a: SimpleNamespace(stdout=json.dumps(versions)),
    )
    assert (
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-h100-v1.json", "c")[
            "runtime_versions"
        ]
        == versions
    )
    for key, value in [
        ("tensor_values_loaded", 1),
        ("gpu_started", True),
        ("optimizer_steps", 1),
        ("source_dtype", "torch.bfloat16"),
    ]:
        previous = receipt[key]
        receipt[key] = value
        with pytest.raises(ValueError, match="preflight"):
            m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-h100-v1.json", "c")
        receipt[key] = previous
