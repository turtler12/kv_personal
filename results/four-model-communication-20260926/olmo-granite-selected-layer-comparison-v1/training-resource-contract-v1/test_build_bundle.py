"""Protocol-boundary tests for the selected-layer training bundle."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load(ROOT / "build_bundle.py", "selected_layer_training_builder_tested")
producer = load(ROOT / "training_phase.py", "selected_layer_training_producer_tested")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def synthetic_protocol_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    local_root = tmp_path / "training-resource-contract-v1"
    local_init = tmp_path / "initialization-v1"
    local_root.mkdir()
    for name in builder.FILES[:3]:
        (local_root / name).write_text(f"# {name}\n")
    for name in (
        "initialization-independent-acceptance-v1.json",
        "initialization-physical-closure-v1.json",
    ):
        write_json(local_init / name, {"name": name})
    write_json(
        local_root / "initialized-adapter-manifest.json",
        {"name": "initialized-adapter-manifest.json"},
    )
    write_json(local_root / "code-review-v1.json", {"name": "code-review-v1.json"})

    init_output = Path("/remote/selected-layer/initialization-v1/attempt-v1")
    report_remote = init_output / "run-v1/initialization/report.json"
    report_local = (
        local_init / "retrieved-initialization-v1/run-v1/initialization/report.json"
    )
    seeded_proof = {
        "path": "/remote/selected-layer/initialization-v1/attempt-v1/run-v1/initialization/seeded-control-proof.json",
        "bytes": 17,
        "sha256": "a" * 64,
    }
    mapping = [min(index, 31) for index in range(40)]
    write_json(report_local, {"seeded_control_proof": seeded_proof, "mapping": mapping})
    report_binding = builder.bind(report_local, report_remote)
    write_json(
        local_init / "retrieved-initialization-v1/run-v1/result.json",
        {"report": report_binding},
    )

    accepted_train = json.loads(
        (
            STUDY.parent
            / "olmo-granite-route-v1/training-admission-retry-v1/protocol-h100-v1.json"
        ).read_text()
    )
    selected_helper = {
        "path": "/remote/selected-layer/selected_layer_training.py",
        "bytes": 123,
        "sha256": "b" * 64,
    }
    initialized_checkpoint = {
        "path": "/remote/selected-layer/initialized-primary-monotone.pt",
        "bytes": 700,
        "sha256": "c" * 64,
    }
    seeded_checkpoint = {
        "path": "/remote/selected-layer/seeded-untrained.pt",
        "bytes": 700,
        "sha256": "d" * 64,
    }
    monkeypatch.setattr(builder, "ROOT", local_root)
    monkeypatch.setattr(builder, "INIT", local_init)
    return {
        "train": accepted_train,
        "init_config": {
            "output_root": str(init_output),
            "helpers": {"selected_layer_training": selected_helper},
            "plan": {"path": "/remote/PLAN.md", "bytes": 1, "sha256": "e" * 64},
            "plan_approval": {
                "path": "/remote/approval.json",
                "bytes": 1,
                "sha256": "f" * 64,
            },
            "prospective_inputs": {
                "path": "/remote/inputs.json",
                "bytes": 1,
                "sha256": "1" * 64,
            },
            "fresh_dev_acceptance": {
                "path": "/remote/fresh.json",
                "bytes": 1,
                "sha256": "2" * 64,
            },
            "fresh_dev_cases": {
                "path": "/remote/cases.json",
                "bytes": 1,
                "sha256": "3" * 64,
            },
        },
        "init_result": {
            "report": report_binding,
            "initialized_checkpoint": {
                "path": "/remote/initialized-checkpoint.json",
                "bytes": 10,
                "sha256": "5" * 64,
            },
            "seeded_control": {
                "path": "/remote/seeded-control.json",
                "bytes": 10,
                "sha256": "6" * 64,
            },
        },
        "metadata": {
            "initialized_checkpoint": {
                "checkpoint": initialized_checkpoint,
                "adapter_manifest": {"manifest_sha256": "4" * 64},
            },
            "seeded_control": {"checkpoint": seeded_checkpoint},
        },
    }


def test_protocol_matches_frozen_producer_and_stages_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = synthetic_protocol_inputs(tmp_path, monkeypatch)
    config, files = builder.protocol(resolved)

    assert set(config) == producer.TOP_KEYS
    assert set(config["helpers"]) == producer.HELPERS
    assert (
        config["helpers"]["selected_layer_training"]
        == resolved["init_config"]["helpers"]["selected_layer_training"]
    )
    for name, binding in resolved["train"]["helpers"].items():
        if name != "selected_layer_training":
            assert config["helpers"][name] == binding
    assert config["models"] == resolved["train"]["models"]
    assert config["dimensions"] == producer.DIMENSIONS
    assert config["training"] == {
        "updates": 2048,
        "epochs": 1,
        "cases": 2048,
        "objective": "pure_kl",
        "scored_tokens": 64,
    }
    assert config["timeout_seconds"] == 3600
    assert config["inner_timeout_seconds"] == 3480
    assert (
        config["initialized_checkpoint"]
        == resolved["metadata"]["initialized_checkpoint"]["checkpoint"]
    )
    assert (
        config["seeded_control_checkpoint"]
        == resolved["metadata"]["seeded_control"]["checkpoint"]
    )
    assert all(path.suffix != ".pt" for path in files.values())
    assert set(files) == {
        "training_phase.py",
        "launch_training.py",
        "collect_training.py",
        "initialization-independent-acceptance-v1.json",
        "initialization-physical-closure-v1.json",
        "initialized-adapter-manifest.json",
        "code-review-v1.json",
    }


def test_build_refuses_before_initializer_acceptance_without_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "ROOT", tmp_path / "training-resource-contract-v1")
    monkeypatch.setattr(builder, "INIT", tmp_path / "initialization-v1")
    (tmp_path / "training-resource-contract-v1").mkdir()

    with pytest.raises(ValueError, match="regular metadata/code"):
        builder.inputs()
    assert not (tmp_path / "training-resource-contract-v1/protocol-h100-v1.json").exists()
    assert not (tmp_path / "training-resource-contract-v1/upload-v1").exists()


def test_payload_binding_rejects_tensors_and_symlinks(tmp_path: Path) -> None:
    tensor = tmp_path / "checkpoint.pt"
    tensor.write_bytes(b"historical tensor")
    with pytest.raises(ValueError, match="regular metadata/code"):
        builder.bind(tensor)

    target = tmp_path / "metadata.json"
    target.write_text("{}")
    link = tmp_path / "linked.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular metadata/code"):
        builder.bind(link)
