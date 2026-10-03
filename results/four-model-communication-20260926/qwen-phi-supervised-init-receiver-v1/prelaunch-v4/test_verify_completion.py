from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "supervised_receiver_verify_completion", ROOT / "verify_completion.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


VERIFY = load_module()
CANDIDATE = ROOT / "candidate-v4"


def bound(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": VERIFY.sha(path)}


def test_actual_candidate_manifest_and_baseline_checkpoint_contract() -> None:
    candidate_root = CANDIDATE
    stage = candidate_root / "upload-v1"
    manifest = json.loads((candidate_root / "upload-manifest-v1.json").read_text())
    files = VERIFY._validate_manifest(manifest, Path(manifest["remote_directory"]))
    assert manifest["schema"] == "supervised-init-receiver-upload/v1"
    assert len(files) == 48
    assert set(files) == {path.name for path in stage.iterdir() if path.is_file()}

    endpoint = json.loads((stage / "baseline-endpoint.json").read_text())
    assert endpoint["schema"] == "qwen-phi-multisource-adapter/v1"
    assert endpoint["checkpoint"] == {
        "path": (
            "/home/ubuntu/model-mesh-20260926/"
            "qwen-phi-multisource-receiver-v1-initialization-retry-v1/"
            "attempt-v1/gh200/run-v1/recipient/training/multisource/endpoint-02048.pt"
        ),
        "bytes": 444817706,
        "sha256": "24cf1dcaae711e80de9e7e2485c03ab7521b8e18ca67f93d6ddcaae3cbd22bd5",
    }


def test_actual_frozen_native_and_adapter_manifests_are_closed() -> None:
    stage = CANDIDATE / "upload-v1"
    native = json.loads((stage / "native-domain-reference-v1.json").read_text())[
        "model_manifest"
    ]
    adapter = json.loads((stage / "baseline-adapter_after.json").read_text())
    assert native["finite"] is True
    assert (
        native["manifest_sha256"]
        == "a4c0d9a9b633fe53489ca04a47654f945001d8db91546afd25143c560e6d7b64"
    )
    assert native["tensor_count"] == 195
    assert len(native["tensors"]) == 195
    assert adapter["finite"] is True
    assert adapter["tensor_count"] == len(adapter["tensors"])
    assert (
        adapter["manifest_sha256"]
        == "a66ebc7b5e8ec40aa25caab92fb2dc6b63294fdd5c850f4a08b23f7f2d419e9d"
    )


def test_supervised_control_requires_exact_augmented_schema() -> None:
    value = {
        "adapter_class": "MultisourcePositionAwareAdapter",
        "all_parameters_frozen": True,
        "buffer_storage_aliased": False,
        "companion_parameter_count": 13107200,
        "companion_seed": 2026100207,
        "companion_source_layers": VERIFY.COMPANION_SOURCES,
        "companion_target_layers": VERIFY.COMPANION_TARGETS,
        "copied_buffers": VERIFY.COPIED_BUFFERS,
        "endpoint_parameters_copied": False,
        "finite": True,
        "fresh_trainable_parameter_names": VERIFY.FRESH_PARAMETER_NAMES,
        "fresh_trainable_parameters": 110444544,
        "normalization_sha256": "a" * 64,
        "parameter_storage_aliased": False,
        "schema": "qwen-phi-multisource-untrained-control/v1",
        "seed": 2026100207,
        "study_role": "supervised_initializer_architecture_matched_untrained_control",
        "supervised_endpoint_parameters_copied": False,
        **VERIFY.FLAGS,
    }
    for label in VERIFY.LABELS:
        VERIFY._validate_default_control(label, value)
    for key, replacement in (
        ("supervised_endpoint_parameters_copied", True),
        ("seed", 2026100205),
        ("quality_certified", True),
    ):
        changed = {**value, key: replacement}
        with pytest.raises(ValueError):
            VERIFY._validate_default_control("supervised_reduced_rank", changed)


@pytest.mark.parametrize("name", VERIFY.NORMALIZATION_BUFFERS)
def test_all_six_initialization_normalization_buffers_are_crosslinked(
    name: str,
) -> None:
    report = json.loads(
        (CANDIDATE / "upload-v1/baseline-initialization_report.json").read_text()
    )
    baseline = report["adapter_manifest"]
    VERIFY._normalization_crosslink(baseline, baseline)
    changed = json.loads(json.dumps(baseline))
    row = next(row for row in changed["tensors"] if row["name"] == name)
    row["sha256"] = "0" * 64
    with pytest.raises(ValueError, match=name):
        VERIFY._normalization_crosslink(changed, baseline)


def test_control_digest_is_bound_to_accepted_baseline_receipt(tmp_path: Path) -> None:
    control = {
        "schema": "qwen-phi-multisource-untrained-control/v1",
        "adapter_class": "MultisourcePositionAwareAdapter",
        "copied_buffers": VERIFY.COPIED_BUFFERS,
        "companion_target_layers": VERIFY.COMPANION_TARGETS,
        "companion_source_layers": VERIFY.COMPANION_SOURCES,
        "normalization_sha256": "a" * 64,
    }
    control_path = tmp_path / "control.json"
    control_path.write_text(json.dumps(control))
    closure = {
        "frozen_evidence": {
            "evaluation": {
                "multisource": {
                    "control": {
                        "path": str(control_path),
                        "sha256": VERIFY.sha(control_path),
                    }
                }
            }
        }
    }
    closure_path = tmp_path / "closure.json"
    closure_path.write_text(json.dumps(closure))
    protocol = {"baseline_reference": {"physical_closure": bound(closure_path)}}
    assert VERIFY._accepted_control_normalization(protocol) == "a" * 64
    control_path.write_text(json.dumps({**control, "normalization_sha256": "b" * 64}))
    with pytest.raises(ValueError, match="content changed"):
        VERIFY._accepted_control_normalization(protocol)


def test_initialization_post_parameters_crosslink_to_manifest() -> None:
    report = json.loads(
        (CANDIDATE / "upload-v1/baseline-initialization_report.json").read_text()
    )
    assert VERIFY._initialization_state_crosslink(report) == report["adapter_manifest"]
    changed = json.loads(json.dumps(report))
    changed["post_initialize_parameters"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="post-parameter"):
        VERIFY._initialization_state_crosslink(changed)


def test_sources_stat_train_and_rehash_dev_only(tmp_path: Path) -> None:
    train_a, train_b, dev = (tmp_path / name for name in ("a.pt", "b.pt", "c.pt"))
    train_a.write_bytes(b"train-a")
    train_b.write_bytes(b"train-b")
    dev.write_bytes(b"dev")
    cases = {
        "cases": [
            {"id": "a", "study_split": "training"},
            {"id": "b", "study_split": "training"},
            {"id": "c", "study_split": "validation"},
        ]
    }
    data = tmp_path / "cases.json"
    data.write_text(json.dumps(cases))
    index = tmp_path / "index.json"
    index.write_text(
        json.dumps({"a": {"file": bound(train_a)}, "b": {"file": bound(train_b)}})
    )
    closure = tmp_path / "closure.json"
    closure.write_text(
        json.dumps(
            {
                "verdict": "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE",
                "task_pids_absent": True,
                "lock_released": True,
                "source_closure": {"entries": 3, "training_statted": 2},
            }
        )
    )
    files = [
        {"case_id": "a", "file": bound(train_a)},
        {"case_id": "b", "file": bound(train_b)},
        {"case_id": "c", "file": bound(dev)},
    ]
    receipt = {
        "case_ids": ["a", "b", "c"],
        "files": files,
        "source_files_unchanged": True,
        **VERIFY.FLAGS,
    }
    parent = tmp_path / "attempt"
    recipient_root = parent / "run-v1/recipient"
    recipient_root.mkdir(parents=True)
    for name in ("source-files-before.json", "source-files-after.json"):
        (recipient_root / name).write_text(json.dumps(receipt))
    protocol = {
        "data": bound(data),
        "training_capture_index": bound(index),
        "baseline_reference": {"physical_closure": bound(closure)},
    }
    observed = VERIFY._sources(
        parent,
        protocol,
        {"source_files_after": receipt},
        expected_training=2,
        expected_validation=1,
    )
    assert observed["training_statted"] == 2
    assert observed["training_rehashed"] == 0
    assert observed["validation_rehashed"] == 1
    assert observed["validation"][0]["rehashed"] is True


def test_lifecycle_precedes_endpoints_and_expensive_dev_rehash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    monkeypatch.setattr(
        VERIFY, "_installed", lambda _root: order.append("installed") or {}
    )
    monkeypatch.setattr(VERIFY, "load", lambda _path: {**VERIFY.FLAGS})
    monkeypatch.setattr(
        VERIFY,
        "_terminal",
        lambda _parent: order.append("terminal")
        or {"pid": 1, "monitor_pid": 2, "recipient": {}},
    )
    monkeypatch.setattr(
        VERIFY,
        "_require_owned_pids_absent",
        lambda *_args: order.append("pids"),
    )
    monkeypatch.setattr(
        VERIFY,
        "_endpoints_controls_and_model",
        lambda *_args: order.append("endpoints") or {},
    )
    monkeypatch.setattr(
        VERIFY, "_sources", lambda *_args: order.append("sources") or {}
    )
    VERIFY._bound_evidence(tmp_path, tmp_path / "attempt-v1/gh200", tmp_path / "proc")
    assert order == ["installed", "terminal", "pids", "endpoints", "sources"]


def test_command_is_exact_gh_host_and_cpu_only() -> None:
    command = VERIFY.command()
    assert f"ubuntu@{VERIFY.HOST}" in command
    assert VERIFY.HOST == "192.222.58.253"
    source = (ROOT / "verify_completion.py").read_text()
    assert "import torch" not in source
    assert "import transformers" not in source
    assert "os.O_NOFOLLOW" in source
    assert "fcntl.LOCK_EX | fcntl.LOCK_NB" in source
    assert VERIFY.LOCAL_CANDIDATE == "candidate-v4"


def test_owned_pids_must_be_absent_before_physical_checks(tmp_path: Path) -> None:
    terminal = {"pid": 40, "monitor_pid": 41}
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "40").mkdir()
    with pytest.raises(ValueError, match="still alive"):
        VERIFY._require_owned_pids_absent(terminal, proc)
