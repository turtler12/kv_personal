from __future__ import annotations
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import json
import pytest

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "matched_operate_test", HERE / "operate_evaluation.py"
    )
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cpu_preflight_exact_dev_only_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    m = load()
    config_sha = "a" * 64
    receipt = {
        "schema": "olmo-granite-primary-capacity-evaluation-cpu-validation/v1",
        "config_sha256": config_sha,
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "checkpoint_files_statted": 3,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(
            (
                "resource_guard",
                "roster_runtime",
                "mesh_architectures",
                "mesh_rendering",
                "continuation_scoring",
                "mesh_adapter",
                "transfer_controls",
                "transfer_runtime",
                "selected_layer_training",
                "fit_probe",
                "primary_capacity_adapter",
            )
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
        _remote_command=lambda *a, **k: SimpleNamespace(stdout=json.dumps(receipt)),
        _remote_python=lambda *a, **k: SimpleNamespace(stdout=json.dumps(versions)),
    )
    assert (
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-h100-v1.json", config_sha)[
            "source_files_statted"
        ]
        == 64
    )


def test_status_uses_actual_dev_only_measurement_names() -> None:
    source = load().status_script()
    assert (
        "fixed_primary_control_endpoint_02048" in source
        and "independent_rank64_treatment_endpoint_02048" in source
    )
    assert "evaluation/{label}-measurements.jsonl" in source
    assert "scope in ('dev','train')" not in source


def test_readiness_has_no_retry_or_training_scope_fields() -> None:
    source = (HERE / "operate_evaluation.py").read_text()
    assert "retry_amendment_sha256" not in source
    assert "historical_native_files_statted" not in source
    assert "checkpoint_files_statted" in source


def test_readiness_matches_actual_payload_member_names() -> None:
    m = load()
    files = {
        name: {"sha256": value}
        for name, value in {
            "evaluate_phase.py": "a" * 64,
            "launch_evaluation.py": "b" * 64,
            "collect_evaluation.py": "c" * 64,
            "comparator.py": "d" * 64,
            "code-review-v1.json": "e" * 64,
        }.items()
    }
    review = {
        "schema": "olmo-granite-primary-capacity-evaluation-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_EVALUATION_RUN",
        "approved": True,
        "config_sha256": "1" * 64,
        "manifest_sha256": "2" * 64,
        "archive_sha256": "3" * 64,
        "driver_sha256": "a" * 64,
        "launcher_sha256": "b" * 64,
        "collector_sha256": "c" * 64,
        "comparator_sha256": "d" * 64,
        "code_review_sha256": "e" * 64,
        **m.FLAGS,
    }
    m.validate_review(review, "1" * 64, "2" * 64, "3" * 64, files)
    files["evaluation-code-review-v1.json"] = files.pop("code-review-v1.json")
    with pytest.raises(ValueError, match="inventory changed"):
        m.validate_review(review, "1" * 64, "2" * 64, "3" * 64, files)
