from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "capacity_training_operator", ROOT / "operate_training.py"
)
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
        "schema": "olmo-granite-primary-capacity-paired-training-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "arms_verified": 2,
        "total_updates_planned": 4096,
        "unique_source_files_statted": 2048,
        "initialized_checkpoint_files_statted": 1,
        "seeded_control_files_statted": 1,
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
        )["arms_verified"]
        == 2
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema", "bad"),
        ("arms_verified", 3),
        ("total_updates_planned", 2048),
        ("unique_source_files_statted", 2047),
        ("initialized_checkpoint_files_statted", 2),
        ("seeded_control_files_statted", 0),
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
                "training_phase.py",
                "launch_training.py",
                "collect_training.py",
                "code-review-v1.json",
                "feasibility-acceptance.json",
                "feasibility-result.json",
                "feasibility-physical-closure.json",
                "predecessor-config.json",
            ),
            1,
        )
    }
    config = {
        "proposal_review": {"sha256": "9" * 64},
        "serialization_bound_review": {"sha256": "a" * 64},
        "adapter_review": {"sha256": "b" * 64},
        "primary_capacity_adapter": {"sha256": "c" * 64},
    }
    row = {
        "schema": "olmo-granite-primary-capacity-paired-training-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_PAIRED_TRAINING_RUN",
        "approved": True,
        "config_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "archive_sha256": "c" * 64,
        "driver_sha256": files["training_phase.py"]["sha256"],
        "launcher_sha256": files["launch_training.py"]["sha256"],
        "collector_sha256": files["collect_training.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "proposal_review_sha256": config["proposal_review"]["sha256"],
        "serialization_bound_review_sha256": config["serialization_bound_review"][
            "sha256"
        ],
        "adapter_review_sha256": config["adapter_review"]["sha256"],
        "feasibility_acceptance_sha256": files["feasibility-acceptance.json"]["sha256"],
        "feasibility_result_sha256": files["feasibility-result.json"]["sha256"],
        "feasibility_physical_closure_sha256": files[
            "feasibility-physical-closure.json"
        ]["sha256"],
        "predecessor_config_sha256": files["predecessor-config.json"]["sha256"],
        "primary_capacity_adapter_sha256": config["primary_capacity_adapter"]["sha256"],
        **FLAGS,
    }
    operator.validate_review(row, "a" * 64, "b" * 64, "c" * 64, files, config)
    bad = dict(row)
    bad["collector_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        operator.validate_review(bad, "a" * 64, "b" * 64, "c" * 64, files, config)


def test_actual_builder_exact_payload_validates_readiness():
    builder_spec = importlib.util.spec_from_file_location(
        "primary_training_builder_for_operator", ROOT / "build_training_bundle.py"
    )
    assert builder_spec and builder_spec.loader
    builder = importlib.util.module_from_spec(builder_spec)
    builder_spec.loader.exec_module(builder)
    sources = builder.file_sources()
    resolved = {
        "predecessor": json.loads(
            (builder.FEASIBILITY / "protocol-h100-v1.json").read_bytes()
        ),
        "payloads": {
            name: b"{}\n" if name == "code-review-v1.json" else path.read_bytes()
            for name, path in sources.items()
        },
    }
    config, payloads = builder.protocol(resolved)
    protocol_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    payloads = {**payloads, "protocol-h100-v1.json": protocol_raw}
    files = {
        name: builder.binding(raw, builder.REMOTE / name)
        for name, raw in payloads.items()
    }
    assert len(files) == 11
    row = {
        "schema": "olmo-granite-primary-capacity-paired-training-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_PAIRED_TRAINING_RUN",
        "approved": True,
        "config_sha256": hashlib.sha256(protocol_raw).hexdigest(),
        "manifest_sha256": "b" * 64,
        "archive_sha256": "c" * 64,
        "driver_sha256": files["training_phase.py"]["sha256"],
        "launcher_sha256": files["launch_training.py"]["sha256"],
        "collector_sha256": files["collect_training.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "proposal_review_sha256": config["proposal_review"]["sha256"],
        "serialization_bound_review_sha256": config["serialization_bound_review"][
            "sha256"
        ],
        "adapter_review_sha256": config["adapter_review"]["sha256"],
        "feasibility_acceptance_sha256": files["feasibility-acceptance.json"]["sha256"],
        "feasibility_result_sha256": files["feasibility-result.json"]["sha256"],
        "feasibility_physical_closure_sha256": files[
            "feasibility-physical-closure.json"
        ]["sha256"],
        "predecessor_config_sha256": files["predecessor-config.json"]["sha256"],
        "primary_capacity_adapter_sha256": config["primary_capacity_adapter"]["sha256"],
        **FLAGS,
    }
    operator.validate_review(
        row,
        row["config_sha256"],
        row["manifest_sha256"],
        row["archive_sha256"],
        files,
        config,
    )


def test_verified_bytes_rejects_symlink(tmp_path):
    target = tmp_path / "a.py"
    target.write_text("pass")
    link = tmp_path / "b.py"
    link.symlink_to(target)
    with pytest.raises(OSError):
        operator._verified_bytes(link)


def test_status_counts_actual_per_arm_update_paths(tmp_path):
    run = tmp_path / "run-v1"
    for arm, count in (
        ("fixed_primary_control", 7),
        ("independent_rank64_treatment", 3),
    ):
        folder = run / arm
        folder.mkdir(parents=True)
        (folder / "updates.jsonl").write_text("{}\n" * count)
        (folder / f"adapter-endpoint-{arm}-02048.pt").write_bytes(b"not-read")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
    nvidia.chmod(0o755)
    environment = dict(os.environ)
    environment["PATH"] = str(fake_bin) + os.pathsep + environment.get("PATH", "")
    result = subprocess.run(
        [sys.executable, "-c", operator.status_script(), str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    status = json.loads(result.stdout)
    assert status["arm_updates"] == {
        "fixed_primary_control": 7,
        "independent_rank64_treatment": 3,
    }
    assert status["endpoint_files"] == 2
