from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import pytest

SPEC = importlib.util.spec_from_file_location(
    "evaluation_operator_test", Path(__file__).with_name("operate_evaluation.py")
)
assert SPEC and SPEC.loader
operator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(operator)


def receipt():
    return {
        "schema": "qwen-granite-coverage-extension-evaluation-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "torch_imported": True,
        "cuda_initialized": False,
        "gpu_started": False,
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
                "transfer_controls",
                "fit_probe",
            ]
        ),
    }


@pytest.mark.parametrize(
    "mutation",
    [
        {"schema": "wrong"},
        {"cuda_initialized": True},
        {"gpu_started": True},
        {"gpu_started": 0},
        {"config_sha256": "b" * 64},
        {"imported_helpers": []},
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


@pytest.mark.parametrize("changed", ["driver", "launcher", "collector", "comparator", "postprocessor"])
def test_readiness_binds_every_executed_and_classifying_component(changed):
    filenames = {"driver": "eval_phase.py", "launcher": "launch_evaluation.py",
                 "collector": "collect_evaluation.py", "comparator": "compare_extension.py",
                 "postprocessor": "evaluate_extension.py"}
    files = {name: {"sha256": "a" * 64} for name in filenames.values()}
    review = {"schema": "qwen-granite-coverage-extension-evaluation-independent-readiness/v1",
              "verdict": "APPROVE_FIXED_EVALUATION_RUN", "approved": True,
              "config_sha256": "c" * 64, "manifest_sha256": "d" * 64,
              "archive_sha256": "e" * 64,
              **{key + "_sha256": "a" * 64 for key in filenames},
              **{key: False for key in ("quality_certified", "qualification_allowed",
                                       "route_qualified", "promotion_allowed", "winner_selected")}}
    operator.validate_review(review, "c" * 64, "d" * 64, "e" * 64, files)
    files[filenames[changed]]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="readiness"):
        operator.validate_review(review, "c" * 64, "d" * 64, "e" * 64, files)
