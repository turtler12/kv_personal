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
        "schema": "qwen-granite-latent-capacity-paired-training-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "torch_imported": True,
        "cuda_initialized": False,
        "training_cases_verified": 960,
        "dev_cases_verified_metadata_only": 64,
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
                "capacity_adapter",
                "feasibility_phase",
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
        {"dev_cases_verified_metadata_only": 0},
        {"quality_certified": True},
        {"tensor_values_loaded": 1},
        {"gpu_started": True},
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
        "matched_fresh_actual_cpu_receipt",
        Path(__file__).with_name("training_phase.py"),
    )
    assert spec and spec.loader
    phase = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase)
    path = tmp_path / "config.json"
    path.write_text("{}")
    # This test isolates the emitted receipt; producer tests cover metadata and
    # physical stat validation. No model or real tensor is loaded here.
    monkeypatch.setattr(
        phase,
        "validate_config",
        lambda *_args: {
            "source_manifest": {"records": []},
            "validation_ids": list(range(64)),
        },
    )
    monkeypatch.setattr(phase, "load_helpers", lambda *_args: phase.HELPERS)
    actual = phase.validate_only(path, "a" * 64)
    assert actual == receipt()


def test_readiness_binds_collector_and_code_review():
    files = {
        name: {"sha256": str(i) * 64}
        for i, name in enumerate(
            (
                "training_phase.py",
                "launch_training.py",
                "collect_training.py",
                "training-code-review-v1.json",
            ),
            1,
        )
    }
    value = {
        "schema": "qwen-granite-latent-capacity-paired-training-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PAIRED_LATENT_CAPACITY_TRAINING_RUN",
        "approved": True,
        "config_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "archive_sha256": "c" * 64,
        "driver_sha256": files["training_phase.py"]["sha256"],
        "launcher_sha256": files["launch_training.py"]["sha256"],
        "collector_sha256": files["collect_training.py"]["sha256"],
        "code_review_sha256": files["training-code-review-v1.json"]["sha256"],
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
    }
    operator.validate_review(value, "a" * 64, "b" * 64, "c" * 64, files)
    for key in ("collector_sha256", "code_review_sha256"):
        bad = dict(value)
        bad[key] = "f" * 64
        with pytest.raises(ValueError):
            operator.validate_review(bad, "a" * 64, "b" * 64, "c" * 64, files)


def test_operator_metadata_reader_rejects_symlink(tmp_path):
    target = tmp_path / "actual.py"
    target.write_text("pass")
    link = tmp_path / "link.py"
    link.symlink_to(target)
    with pytest.raises(OSError):
        operator._verified_bytes(link)
