from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent


def load_operator():
    spec = importlib.util.spec_from_file_location(
        "gate_feasibility_operator", ROOT / "operate.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_readiness_rejects_promotion_and_stale_amendment():
    m = load_operator()
    names = {
        "driver": "feasibility_phase.py",
        "launcher": "launch_feasibility.py",
        "collector": "collect_feasibility.py",
        "code_review": "code-review-v1.json",
        "resource_amendment": "feasibility-resource-amendment-v1.json",
        "amendment_review": "feasibility-resource-amendment-review-v1.json",
        "retry_amendment": "retry-amendment-v1.json",
        "previous_failure": "previous-failure-evidence-v1.json",
        "bit_preservation_amendment": "BIT-PRESERVATION-AMENDMENT.md",
        "bit_preservation_approval": "bit-preservation-plan-review-v1.json",
        "bit_preservation_diagnostic_result": "bit-preservation-diagnostic-result.json",
        "bit_preservation_diagnostic_closure": "bit-preservation-diagnostic-closure.json",
        "bit_preservation_diagnostic_acceptance": "bit-preservation-diagnostic-acceptance.json",
        "memory_amendment": "MEMORY-AMENDMENT.md",
        "memory_approval": "memory-plan-review-v1.json",
        "memory_failure": "memory-failure-evidence-v1.json",
        "original_exact_zero_gate": "original_exact_zero_gate.py",
        "exact_zero_gate": "exact_zero_gate.py",
        "allocator_amendment": "ALLOCATOR-AMENDMENT.md",
        "allocator_approval": "allocator-plan-review-v1.json",
        "allocator_failure": "allocator-failure-evidence-v1.json",
        "allocator_raw_failure": "allocator-raw-failure-response-v1.json",
    }
    files = {name: {"sha256": str(i) * 64} for i, name in enumerate(names.values())}
    review = {
        "schema": "olmo-granite-two-source-gate-feasibility-allocator42-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_ALLOCATOR42_FEASIBILITY",
        "approved": True,
        "config_sha256": "c",
        "manifest_sha256": "m",
        "archive_sha256": "a",
        **{key + "_sha256": files[name]["sha256"] for key, name in names.items()},
        **m.FLAGS,
    }
    m.validate_review(review, "c", "m", "a", files)
    for changes in (
        {"route_qualified": True},
        {"resource_amendment_sha256": "old"},
        {"retry_amendment_sha256": "old"},
        {"previous_failure_sha256": "old"},
        {"bit_preservation_diagnostic_acceptance_sha256": "old"},
        {"memory_failure_sha256": "old"},
        {"original_exact_zero_gate_sha256": "old"},
        {"exact_zero_gate_sha256": "old"},
        {"allocator_approval_sha256": "old"},
        {"extra": True},
    ):
        with pytest.raises(ValueError, match="readiness"):
            m.validate_review(dict(review, **changes), "c", "m", "a", files)


def test_cpu_preflight_rejects_tensor_load_or_missing_helpers():
    m = load_operator()
    receipt = {
        "schema": "olmo-granite-two-source-gate-feasibility-cpu-validation/v1",
        "config_sha256": "c",
        "cpu_validation_passed": True,
        "probes_verified": 4,
        "forward_backward_passes_planned": 8,
        "optimizer_steps_planned": 4,
        "unique_source_files_statted": 2,
        "initialized_checkpoint_files_statted": 1,
        "seeded_control_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(
            [
                "resource_guard",
                "roster_runtime",
                "mesh_architectures",
                "mesh_rendering",
                "continuation_scoring",
                "mesh_adapter",
                "objective_switch",
                "train_core",
                "transfer_runtime",
                "selected_layer_training",
                "fit_probe",
                "exact_zero_gate",
            ]
        ),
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
        _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt)),
        _remote_python=lambda *_a: SimpleNamespace(stdout=json.dumps(versions)),
    )
    assert (
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-h100-v1.json", "c")[
            "runtime_versions"
        ]
        == versions
    )
    receipt["tensor_values_loaded"] = 1
    with pytest.raises(ValueError, match="preflight"):
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-h100-v1.json", "c")
    receipt["tensor_values_loaded"] = 0
    receipt["imported_helpers"].remove("resource_guard")
    with pytest.raises(ValueError, match="preflight"):
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-h100-v1.json", "c")
