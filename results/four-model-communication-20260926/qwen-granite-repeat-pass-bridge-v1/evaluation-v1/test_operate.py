from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parent


def load():
    s = importlib.util.spec_from_file_location("op", ROOT / "operate.py")
    assert s and s.loader
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_exact_cpu_receipt():
    m = load()
    receipt = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-cpu-validation/v1",
        "config_sha256": "c",
        "cpu_validation_passed": True,
        "cases_verified": 64,
        "source_files_statted": 64,
        "native_files_statted": 64,
        "checkpoint_files_statted": 2,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "training_performed": False,
        "data_selection_performed": False,
        "source_capture_performed": False,
        "native_reference_creation_performed": False,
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
        _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt)),
        _remote_python=lambda *_a: SimpleNamespace(stdout=json.dumps(versions)),
    )
    assert (
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-gh200-v1.json", "c")[
            "cases_verified"
        ]
        == 64
    )
    receipt["tensor_values_loaded"] = 1
    with pytest.raises(ValueError):
        m.cpu_preflight(base, m.REMOTE / "code-v1/protocol-gh200-v1.json", "c")


def test_status_uses_bridge_row_name():
    s = load().status_script()
    assert "dev-current_endpoint_00576-measurements.jsonl" in s and "train-" not in s
