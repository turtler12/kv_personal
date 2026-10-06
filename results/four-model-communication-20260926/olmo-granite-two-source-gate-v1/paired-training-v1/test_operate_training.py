from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent
HELPERS = sorted(
    (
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
    )
)


def load_operator():
    spec = importlib.util.spec_from_file_location(
        "paired_training_operator_tested", ROOT / "operate_training.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def readiness_files() -> dict[str, dict[str, str]]:
    names = (
        "training_phase.py",
        "launch_training.py",
        "collect_training.py",
        "code-review-v1.json",
        "RESOURCE-AMENDMENT.md",
        "resource-plan-review-v1.json",
        "feasibility-independent-acceptance-v1.json",
        "feasibility-result.json",
        "feasibility-physical-closure.json",
        "predecessor-config.json",
        "exact_zero_gate.py",
    )
    return {name: {"sha256": f"{index:064x}"} for index, name in enumerate(names, 1)}


def test_exact_readiness_rejects_changed_lineage_and_extra_fields() -> None:
    operator = load_operator()
    files = readiness_files()
    review = {
        "schema": "olmo-granite-two-source-gate-paired-training-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PAIRED_TRAINING_RUN",
        "approved": True,
        "config_sha256": "c",
        "manifest_sha256": "m",
        "archive_sha256": "a",
        "driver_sha256": files["training_phase.py"]["sha256"],
        "launcher_sha256": files["launch_training.py"]["sha256"],
        "collector_sha256": files["collect_training.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "paired_resource_amendment_sha256": files["RESOURCE-AMENDMENT.md"]["sha256"],
        "paired_resource_review_sha256": files["resource-plan-review-v1.json"][
            "sha256"
        ],
        "feasibility_acceptance_sha256": files[
            "feasibility-independent-acceptance-v1.json"
        ]["sha256"],
        "feasibility_result_sha256": files["feasibility-result.json"]["sha256"],
        "feasibility_physical_closure_sha256": files[
            "feasibility-physical-closure.json"
        ]["sha256"],
        "predecessor_config_sha256": files["predecessor-config.json"]["sha256"],
        "exact_zero_gate_sha256": files["exact_zero_gate.py"]["sha256"],
        **operator.FLAGS,
    }
    operator.validate_review(review, "c", "m", "a", files)
    for changes in (
        {"route_qualified": True},
        {"feasibility_acceptance_sha256": "old"},
        {"predecessor_config_sha256": "old"},
        {"exact_zero_gate_sha256": "old"},
        {"extra": True},
    ):
        with pytest.raises(ValueError, match="readiness"):
            operator.validate_review(dict(review, **changes), "c", "m", "a", files)


def test_cpu_preflight_requires_exact_metadata_only_receipt() -> None:
    operator = load_operator()
    receipt = {
        "schema": "olmo-granite-two-source-gate-paired-training-cpu-validation/v1",
        "config_sha256": "c",
        "cpu_validation_passed": True,
        "arms_verified": 2,
        "total_updates_planned": 4096,
        "unique_source_files_statted": 2048,
        "initialized_checkpoint_files_statted": 1,
        "seeded_control_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": HELPERS,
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
        _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt)),
        _remote_python=lambda *_a: SimpleNamespace(stdout=json.dumps(versions)),
    )
    assert (
        operator.cpu_preflight(
            base, operator.REMOTE / "code-v1/protocol-h100-v1.json", "c"
        )["runtime_versions"]
        == versions
    )
    for field, hostile in (
        ("tensor_values_loaded", 1),
        ("total_updates_planned", 2048),
        ("arms_verified", 1),
    ):
        original = receipt[field]
        receipt[field] = hostile
        with pytest.raises(ValueError, match="preflight"):
            operator.cpu_preflight(
                base, operator.REMOTE / "code-v1/protocol-h100-v1.json", "c"
            )
        receipt[field] = original
    receipt["unexpected"] = False
    with pytest.raises(ValueError, match="preflight"):
        operator.cpu_preflight(
            base, operator.REMOTE / "code-v1/protocol-h100-v1.json", "c"
        )
