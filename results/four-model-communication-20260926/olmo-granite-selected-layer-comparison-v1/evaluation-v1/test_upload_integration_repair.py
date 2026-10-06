"""End-to-end local bundle coverage for the 51-file evaluation payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

import build_bundle as builder
import operate_evaluation as operator


def canonical_config(config: dict[str, Any]) -> str:
    raw = json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def build_51_file_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "evaluation-v1"
    root.mkdir(parents=True)
    for filename in builder.CODE_FILES.values():
        (root / filename).write_text(f"# frozen {filename}\n")
    inputs: dict[str, Path] = {}
    source = tmp_path / "inputs"
    source.mkdir()
    helper_names = {
        "continuation_scoring.py", "fit_probe.py", "mesh_adapter.py",
        "mesh_architectures.py", "mesh_rendering.py", "resource_guard.py",
        "roster_runtime.py", "selected_layer_training.py", "transfer_controls.py",
        "transfer_runtime.py",
    }
    code_names = set(builder.CODE_FILES.values())
    metadata_names = builder.EXPECTED_FILES - helper_names - code_names - {"protocol-h100-v1.json"}
    for index, name in enumerate(sorted(metadata_names)):
        path = source / name
        path.write_text(json.dumps({"index": index}) + "\n" if path.suffix == ".json" else "plan\n")
        inputs[path.stem if path.suffix == ".json" else "plan"] = path
    helpers = {}
    for name in sorted(helper_names):
        path = source / name
        path.write_text(f"# {name}\n")
        helpers[name.removesuffix(".py")] = path
    config = {"schema": "test/v1", "worker_id": "h100", "helpers": {}}
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "inputs", lambda: inputs)
    monkeypatch.setattr(builder, "protocol", lambda _files: config)
    monkeypatch.setattr(builder, "helper_sources", lambda _config: helpers)
    review = {
        "schema": "olmo-granite-selected-layer-comparison-evaluation-code-review/v1",
        "verdict": "APPROVE_SELECTED_LAYER_HELD_OUT_EVALUATION_CODE",
        "approved": True,
        "config_sha256": canonical_config(config),
        **{
            name: builder.local_binding(root / filename)
            for name, filename in builder.CODE_FILES.items()
        },
        **builder.FLAGS,
    }
    (root / "evaluation-code-review-v1.json").write_text(
        json.dumps(review, sort_keys=True) + "\n"
    )
    manifest = builder.build()
    assert len(manifest["files"]) == 51
    assert manifest["remote_directory"] == str(builder.REMOTE)
    assert manifest["contains_tensors"] is False
    return root


def test_actual_build_loads_through_task_local_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_51_file_bundle(tmp_path, monkeypatch)
    monkeypatch.setattr(operator, "ROOT", root)
    manifest, _manifest_sha, _archive_sha, protocol_sha = operator._local_bundle("h100")
    assert len(manifest["files"]) == operator.EXACT_FILES == 51
    assert set(manifest["files"]) == builder.EXPECTED_FILES == operator.EXPECTED_FILES
    assert protocol_sha == manifest["files"]["protocol-h100-v1.json"]["sha256"]


@pytest.mark.parametrize(
    "mutation", ["schema", "count", "protocol", "archive", "pt", "substitution"]
)
def test_task_local_bundle_rejects_contract_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    root = build_51_file_bundle(tmp_path, monkeypatch)
    monkeypatch.setattr(operator, "ROOT", root)
    manifest_path = root / "upload-manifest-v1.json"
    manifest = json.loads(manifest_path.read_bytes())
    if mutation == "schema":
        manifest["schema"] = "selected-layer-upload/v1"
        manifest_path.write_text(json.dumps(manifest) + "\n")
    elif mutation == "count":
        manifest["files"].pop(next(iter(manifest["files"])))
        manifest_path.write_text(json.dumps(manifest) + "\n")
    elif mutation == "protocol":
        (root / "protocol-h100-v1.json").write_text("{}\n")
    elif mutation == "archive":
        with (root / "code-config-data-v1.tar.gz").open("ab") as stream:
            stream.write(b"changed")
    else:
        old = next(iter(manifest["files"]))
        manifest["files"].pop(old)
        name = "malicious.pt" if mutation == "pt" else "substituted.json"
        path = root / "upload-v1" / name
        path.write_bytes(b"not allowed")
        manifest["files"][name] = {
            "path": str(operator.REMOTE / "code-v1" / name),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        manifest_path.write_text(json.dumps(manifest) + "\n")
    with pytest.raises((ValueError, OSError)):
        operator._local_bundle("h100")


def test_embedded_remote_install_accepts_exact_51_file_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = build_51_file_bundle(tmp_path / "built", monkeypatch)
    remote = tmp_path / "remote"
    remote.mkdir()
    shutil.copy2(built / "code-config-data-v1.tar.gz", remote)
    manifest = json.loads((built / "upload-manifest-v1.json").read_bytes())
    code = remote / "code-v1"
    manifest["remote_directory"] = str(code)
    for name, binding in manifest["files"].items():
        binding["path"] = str(code / name)
    manifest_path = remote / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    archive_sha = hashlib.sha256(
        (remote / "code-config-data-v1.tar.gz").read_bytes()
    ).hexdigest()
    manifest["archive"] = {
        "path": str(remote / "code-config-data-v1.tar.gz"),
        "bytes": (remote / "code-config-data-v1.tar.gz").stat().st_size,
        "sha256": archive_sha,
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            operator.REMOTE_INSTALL,
            str(remote),
            str(code),
            manifest_sha,
            archive_sha,
            json.dumps(sorted(operator.EXPECTED_FILES)),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    receipt = json.loads(completed.stdout)
    assert receipt["installed"] is True
    assert receipt["files"] == 51
    assert len(list(code.iterdir())) == 51
    verified = subprocess.run(
        [
            sys.executable, "-c", operator.REMOTE_VERIFY, str(remote), str(code),
            manifest_sha, json.dumps(sorted(operator.EXPECTED_FILES)),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(verified.stdout)["files"] == 51


@pytest.mark.parametrize("replacement", ["malicious.pt", "substituted.json"])
def test_embedded_remote_verify_rejects_51_file_name_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    built = build_51_file_bundle(tmp_path / "built", monkeypatch)
    remote = tmp_path / "remote"
    code = remote / "code-v1"
    remote.mkdir()
    shutil.copytree(built / "upload-v1", code)
    shutil.copy2(built / "code-config-data-v1.tar.gz", remote)
    manifest = json.loads((built / "upload-manifest-v1.json").read_bytes())
    old = next(iter(manifest["files"]))
    manifest["files"][replacement] = manifest["files"].pop(old)
    manifest["files"][replacement]["path"] = str(code / replacement)
    manifest["remote_directory"] = str(code)
    archive = remote / "code-config-data-v1.tar.gz"
    manifest["archive"] = {
        "path": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    manifest_path = remote / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    completed = subprocess.run(
        [
            sys.executable, "-c", operator.REMOTE_VERIFY, str(remote), str(code),
            manifest_sha, json.dumps(sorted(operator.EXPECTED_FILES)),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "manifest contract changed" in completed.stderr
