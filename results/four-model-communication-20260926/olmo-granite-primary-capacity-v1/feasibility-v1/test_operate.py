from __future__ import annotations
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("capacity_operator", ROOT / "operate.py")
assert spec and spec.loader
operator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator)
FLAGS = {
    k: False
    for k in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def receipt():
    return {
        "schema": "olmo-granite-primary-capacity-feasibility-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "probe_cases_verified": 2,
        "probes_verified": 4,
        "probe_source_files_statted": 2,
        "probe_checkpoint_files_statted": 2,
        "predecessor_validation_passed": True,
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
                "transfer_runtime",
                "selected_layer_training",
                "objective_switch",
                "train_core",
                "fit_probe",
                "exact_zero_gate",
                "predecessor_phase",
                "primary_capacity_adapter",
            ]
        ),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def base(value):
    versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    return SimpleNamespace(
        REMOTE_PYTHON="python",
        _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(value)),
        _remote_python=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(versions)),
    )


def test_preflight_accepts_exact_receipt():
    assert (
        operator.cpu_preflight(
            base(receipt()), operator.REMOTE / "config.json", "a" * 64
        )["probe_cases_verified"]
        == 2
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema", "bad"),
        ("probe_cases_verified", 3),
        ("probes_verified", False),
        ("probe_source_files_statted", 1),
        ("probe_checkpoint_files_statted", 3),
        ("predecessor_validation_passed", False),
        ("tensor_values_loaded", 1),
        ("gpu_started", True),
        ("cuda_initialized", True),
        ("quality_certified", True),
    ],
)
def test_preflight_rejects_mutations(key, value):
    row = receipt()
    row[key] = value
    with pytest.raises(ValueError, match="CPU preflight failed"):
        operator.cpu_preflight(base(row), operator.REMOTE / "config.json", "a" * 64)


def test_preflight_preserves_remote_error():
    def fail(*_a, **_k):
        raise subprocess.CalledProcessError(1, ["python"], stderr="broken")

    with pytest.raises(RuntimeError, match="broken"):
        operator.cpu_preflight(
            SimpleNamespace(REMOTE_PYTHON="python", _remote_command=fail),
            operator.REMOTE / "x",
            "a" * 64,
        )


def test_readiness_binds_all_reviewed_code():
    files = {
        n: {"sha256": str(i) * 64}
        for i, n in enumerate(
            (
                "probe_phase.py",
                "launch_feasibility.py",
                "collect_feasibility.py",
                "code-review-v1.json",
                "proposal-review.json",
                "serialization-bound-review.json",
                "adapter-review.json",
            ),
            1,
        )
    }
    row = {
        "schema": "olmo-granite-primary-capacity-feasibility-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_FEASIBILITY_RUN",
        "approved": True,
        "config_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "archive_sha256": "c" * 64,
        "driver_sha256": files["probe_phase.py"]["sha256"],
        "launcher_sha256": files["launch_feasibility.py"]["sha256"],
        "collector_sha256": files["collect_feasibility.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "proposal_review_sha256": files["proposal-review.json"]["sha256"],
        "serialization_bound_review_sha256": files["serialization-bound-review.json"][
            "sha256"
        ],
        "adapter_review_sha256": files["adapter-review.json"]["sha256"],
        **FLAGS,
    }
    operator.validate_review(row, "a" * 64, "b" * 64, "c" * 64, files)
    bad = dict(row)
    bad["collector_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        operator.validate_review(bad, "a" * 64, "b" * 64, "c" * 64, files)


def test_verified_bytes_rejects_symlink(tmp_path):
    target = tmp_path / "a.py"
    target.write_text("pass")
    link = tmp_path / "b.py"
    link.symlink_to(target)
    with pytest.raises(OSError):
        operator._verified_bytes(link)
