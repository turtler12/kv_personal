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
        "schema": "qwen-granite-matched-fresh-coverage-evaluation-cpu-validation/v1",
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
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-gh200-v1.json", config_sha)[
            "source_files_statted"
        ]
        == 64
    )


def test_status_uses_actual_dev_only_measurement_names() -> None:
    source = load().status_script()
    assert (
        "repeat_pass_endpoint_02496" in source
        and "fresh_coverage_endpoint_02496" in source
    )
    assert "evaluation/{label}-measurements.jsonl" in source
    assert "scope in ('dev','train')" not in source


def test_readiness_has_no_retry_or_training_scope_fields() -> None:
    source = (HERE / "operate_evaluation.py").read_text()
    assert "retry_amendment_sha256" not in source
    assert "historical_native_files_statted" not in source
    assert "checkpoint_files_statted" in source
