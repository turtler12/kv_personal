"""Reject a launch preflight when imports or the installed runtime have drifted."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "fit_operator_test", Path(__file__).with_name("operate_capture.py")
)
assert SPEC and SPEC.loader
operator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(operator)


def transport(
    *, cuda_initialized: bool = False, version: str = "2.7.0", reused: int = 0
) -> SimpleNamespace:
    receipt = {
        "config_sha256": "bound-config",
        "cpu_validation_passed": True,
        "reused_source_files_verified": reused,
        "torch_imported": True,
        "cuda_initialized": cuda_initialized,
        "imported_helpers": sorted(
            [
                "continuation_scoring",
                "mesh_architectures",
                "mesh_rendering",
                "resource_guard",
                "roster_runtime",
                "transfer_runtime",
            ]
        ),
    }
    versions = {
        "torch": version,
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    return SimpleNamespace(
        REMOTE_PYTHON="/approved/runtime/bin/python",
        _remote_command=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(receipt)
        ),
        _remote_python=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(versions)
        ),
    )


def test_preflight_records_actual_package_versions() -> None:
    receipt = operator.cpu_preflight(
        transport(), PurePosixPath("/approved/config.json"), "bound-config"
    )
    assert receipt["runtime_versions"]["torch"] == "2.7.0"
    assert receipt["cuda_initialized"] is False


@pytest.mark.parametrize(
    "changed", [{"cuda_initialized": True}, {"version": "2.8.0"}, {"reused": 19}]
)
def test_preflight_rejects_cuda_initialization_or_version_drift(changed: dict) -> None:
    with pytest.raises(ValueError):
        operator.cpu_preflight(
            transport(**changed), PurePosixPath("/approved/config.json"), "bound-config"
        )


def test_capture_uses_result_from_actual_training_collector() -> None:
    import ast

    root = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "selected_capture_builder_paths", root / "build_capture_bundle.py"
    )
    assert spec and spec.loader
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    training = root.parent / "training-resource-contract-v1"
    tree = ast.parse((training / "collect_training_endpoint_stat.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    destination = next(
        n.value.right.value for n in main.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "destination" and isinstance(n.value, ast.BinOp)
        and isinstance(n.value.right, ast.Constant)
    )
    assert isinstance(destination, str)
    assert builder.INPUTS["training_result"] == training / destination / "run-v1/result.json"
    assert builder.INPUTS["training_acceptance"].parent == training
    assert builder.INPUTS["training_physical_closure"].parent == training
