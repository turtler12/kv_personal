from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("train_fit_operator", HERE / "operate_evaluation.py")
assert SPEC and SPEC.loader
operator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(operator)


def receipt() -> dict[str, object]:
    return {"schema": "qwen-granite-1536-train-fit-cpu-validation/v1", "config_sha256": "a" * 64, "cpu_validation_passed": True, "gpu_started": False, "training_cases_verified": 64, "dev_source_tensors_loaded": 0, "imported_helpers": sorted(("continuation_scoring", "fit_probe", "mesh_adapter", "mesh_architectures", "mesh_rendering", "resource_guard", "roster_runtime", "selected_layer_training", "transfer_controls", "transfer_runtime")), "torch_imported": True, "cuda_initialized": False, **{key: False for key in operator.FLAGS}}


def test_cpu_preflight_accepts_exact_receipt() -> None:
    base = SimpleNamespace(REMOTE_PYTHON="python", _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt())))
    assert operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)["training_cases_verified"] == 64


@pytest.mark.parametrize("field,value", [("schema", "wrong"), ("training_cases_verified", 63), ("dev_source_tensors_loaded", 1), ("cuda_initialized", True)])
def test_cpu_preflight_rejects_mutations(field: str, value: object) -> None:
    bad = receipt()
    bad[field] = value
    base = SimpleNamespace(REMOTE_PYTHON="python", _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(bad)))
    with pytest.raises(ValueError, match="CPU preflight failed"):
        operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)


def test_readiness_binds_every_runtime_component() -> None:
    files = {name: {"sha256": "a" * 64} for name in ("train_fit_phase.py", "launch_evaluation.py", "collect_train_fit.py", "compare_train_fit.py")}
    review = {"schema": "qwen-granite-1536-train-fit-independent-readiness/v1", "verdict": "APPROVE_FIXED_TRAIN_FIT_RUN", "approved": True, "config_sha256": "b" * 64, "manifest_sha256": "c" * 64, "archive_sha256": "d" * 64, "driver_sha256": "a" * 64, "launcher_sha256": "a" * 64, "collector_sha256": "a" * 64, "comparator_sha256": "a" * 64, **{key: False for key in operator.FLAGS}}
    operator.validate_review(review, "b" * 64, "c" * 64, "d" * 64, files)
    files["collect_train_fit.py"]["sha256"] = "e" * 64
    with pytest.raises(ValueError, match="readiness"):
        operator.validate_review(review, "b" * 64, "c" * 64, "d" * 64, files)


def test_status_includes_launcher_level_failure_evidence() -> None:
    source = (HERE / "operate_evaluation.py").read_text()
    assert "'launcher_error':read(r/'error.json')" in source
    assert "'exit':read(r/'exit.json')" in source
