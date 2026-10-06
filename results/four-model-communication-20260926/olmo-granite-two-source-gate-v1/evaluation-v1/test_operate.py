from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT = Path(__file__).resolve().parent


def load_operator():
    spec = importlib.util.spec_from_file_location(
        "cache_eval_operator", ROOT / "operate.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_transport_compiles_verified_bytes() -> None:
    operator = load_operator()
    base = operator.transport()
    assert callable(base._local_bundle)
    assert base.REMOTE_ROOT == operator.REMOTE


def test_readiness_is_exact_and_unqualified() -> None:
    operator = load_operator()
    files = {
        "evaluate_phase.py": {"sha256": "d" * 64},
        "launch_evaluation.py": {"sha256": "l" * 64},
    }
    review = {
        "schema": "olmo-granite-two-source-gate-evaluation-independent-readiness/v1",
        "verdict": "APPROVE_FROZEN_TWO_SOURCE_GATE_EVALUATION",
        "approved": True,
        "config_sha256": "c" * 64,
        "manifest_sha256": "m" * 64,
        "archive_sha256": "a" * 64,
        "driver_sha256": "d" * 64,
        "launcher_sha256": "l" * 64,
        **operator.FLAGS,
    }
    operator.validate_review(review, "c" * 64, "m" * 64, "a" * 64, files)
    with pytest.raises(ValueError, match="readiness"):
        operator.validate_review(
            {**review, "extra": False}, "c" * 64, "m" * 64, "a" * 64, files
        )


def test_cpu_preflight_requires_exact_receipt_and_versions() -> None:
    operator = load_operator()
    receipt = {
        "schema": "olmo-granite-two-source-gate-evaluation-cpu-validation/v1",
        "config_sha256": "c" * 64,
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "tensor_values_loaded": 0,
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
                "exact_zero_gate",
            )
        ),
        "torch_imported": True,
        "cuda_initialized": False,
        **operator.FLAGS,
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
        _remote_command=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(receipt)
        ),
        _remote_python=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(versions)
        ),
    )
    assert (
        operator.cpu_preflight(base, operator.REMOTE / "code-v1/config.json", "c" * 64)[
            "runtime_versions"
        ]
        == versions
    )
    base._remote_command = lambda *_args, **_kwargs: SimpleNamespace(
        stdout=json.dumps({**receipt, "cuda_initialized": True})
    )
    with pytest.raises(ValueError, match="CPU preflight"):
        operator.cpu_preflight(base, operator.REMOTE / "code-v1/config.json", "c" * 64)


def test_operator_receipt_matches_actual_producer_emission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operator = load_operator()
    spec = importlib.util.spec_from_file_location(
        "cache_eval_actual_producer", ROOT / "evaluate_phase.py"
    )
    assert spec and spec.loader
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(producer, "validate_config", lambda *_args: {})
    monkeypatch.setattr(
        producer,
        "load_helpers",
        lambda _config: {name: object() for name in producer.HELPER_IMPORT_ORDER},
    )
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    emitted = producer.validate_only(config, "c" * 64)
    expected = {
        "schema": "olmo-granite-two-source-gate-evaluation-cpu-validation/v1",
        "config_sha256": "c" * 64,
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "tensor_values_loaded": 0,
        "imported_helpers": sorted(producer.HELPER_IMPORT_ORDER),
        "torch_imported": True,
        "cuda_initialized": False,
        **operator.FLAGS,
    }
    assert emitted == expected
