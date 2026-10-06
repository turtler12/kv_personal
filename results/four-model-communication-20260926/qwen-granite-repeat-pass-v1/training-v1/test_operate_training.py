from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import pytest

SPEC = importlib.util.spec_from_file_location(
    "training_operator_test", Path(__file__).with_name("operate_training.py")
)
assert SPEC and SPEC.loader
operator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(operator)


def receipt():
    return {
        "schema": "qwen-granite-repeat-pass-training-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "torch_imported": True,
        "cuda_initialized": False,
        "training_cases_verified": 960,
        "fresh_dev_cases_verified": 64,
        "dev_source_tensors_loaded": 0,
        **{
            k: False
            for k in (
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            )
        },
        "imported_helpers": sorted(
            [
                "resource_guard",
                "roster_runtime",
                "mesh_adapter",
                "mesh_architectures",
                "mesh_rendering",
                "continuation_scoring",
                "transfer_runtime",
                "selected_layer_training",
                "objective_switch",
                "train_core",
                "fit_probe",
            ]
        ),
    }


@pytest.mark.parametrize(
    "mutation",
    [
        {"schema": "wrong"},
        {"cuda_initialized": True},
        {"dev_source_tensors_loaded": 1},
        {"dev_source_tensors_loaded": False},
        {"config_sha256": "b" * 64},
        {"imported_helpers": []},
        {"training_cases_verified": 511},
        {"fresh_dev_cases_verified": 0},
        {"quality_certified": True},
    ],
)
def test_preflight_rejects_invalid_evidence(mutation):
    value = receipt()
    value.update(mutation)
    base = SimpleNamespace(
        REMOTE_PYTHON="python",
        _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(value)),
    )
    with pytest.raises(ValueError, match="CPU preflight failed"):
        operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)


def test_preflight_accepts_exact_cpu_only_receipt():
    versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    base = SimpleNamespace(
        REMOTE_PYTHON="python",
        _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt())),
        _remote_python=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(versions)),
    )
    assert (
        operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)[
            "runtime_versions"
        ]
        == versions
    )


def test_preflight_preserves_import_error():
    def fail(*_a, **_k):
        raise subprocess.CalledProcessError(1, ["python"], stderr="missing helpers")

    with pytest.raises(RuntimeError, match="missing helpers"):
        operator.cpu_preflight(
            SimpleNamespace(REMOTE_PYTHON="python", _remote_command=fail),
            operator.REMOTE / "config.json",
            "a" * 64,
        )


def test_actual_producer_cpu_receipt_matches_operator_contract(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "repeat_pass_actual_cpu_receipt", Path(__file__).with_name("training_phase.py")
    )
    assert spec and spec.loader
    phase = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase)
    path = tmp_path / "config.json"
    path.write_text("{}")
    # This test isolates the emitted receipt; producer tests cover metadata and
    # physical stat validation. No model or real tensor is loaded here.
    monkeypatch.setattr(phase, "validate_config", lambda *_args: {
        "source_manifest": {"records": []}, "fresh_dev_ids": list(range(64)),
    })
    monkeypatch.setattr(phase, "load_helpers", lambda *_args: phase.HELPERS)
    actual = phase.validate_only(path, "a" * 64)
    assert actual == receipt()
