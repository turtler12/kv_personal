from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mechanism_input_staging", HERE / "input-staging-v1.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STAGING = _load()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fixture(tmp_path: Path) -> tuple[dict[str, Any], Path, Path, Path]:
    local = tmp_path / "local"
    incoming = tmp_path / "incoming"
    local.mkdir()
    incoming.mkdir()
    destination = tmp_path / "destination"
    rows: list[dict[str, Any]] = []
    specifications = [
        *(('capture_shard', f"captures/shards/{index:05d}.pt.zlib") for index in range(24)),
        ("mapper_checkpoint", "mapper/step-00256.pt"),
        *(("qwen_artifact", f"models/qwen3/model-{index:02d}.bin") for index in range(10)),
    ]
    for index, (kind, relative) in enumerate(specifications):
        data = f"bound-file-{index:02d}".encode()
        source = local / f"source-{index:02d}"
        source.write_bytes(data)
        uploaded = incoming / relative
        uploaded.parent.mkdir(parents=True, exist_ok=True)
        uploaded.write_bytes(data)
        row: dict[str, Any] = {
            "kind": kind,
            "local_path": str(source),
            "local_resolved_path": str(source.resolve()),
            "local_symlink_allowed": False,
            "remote_relative_path": relative,
            "remote_path": str(destination / relative),
            "sha256": _sha(data),
            "bytes": len(data),
        }
        if kind == "capture_shard":
            row.update(case_id=f"case-{index:02d}", capture_index=index,
                       decoded_raw={"sha256": "0" * 64, "bytes": len(data) + 1})
        rows.append(row)
    manifest: dict[str, Any] = {
        "schema": STAGING.SCHEMA,
        "authorized_hosts": [{"host": host} for host in sorted(STAGING.AUTHORIZED_HOSTS)],
        "remote_destination_root": str(destination),
        "kind_counts": dict(STAGING.KINDS),
        "total_bytes": sum(int(row["bytes"]) for row in rows),
        "files": rows,
    }
    return manifest, local, incoming, destination


def test_exact_closure_stages_with_exclusive_files(tmp_path: Path) -> None:
    manifest, _local, incoming, destination = _fixture(tmp_path)
    assert STAGING.verify_local_sources(manifest)["files"] == 35
    result = STAGING.stage_inputs(manifest, incoming, destination)
    assert result == {"files": 35, "bytes": manifest["total_bytes"], "verified": True}
    assert STAGING.verify_tree(manifest, destination) == result
    assert len([path for path in destination.rglob("*") if path.is_file()]) == 35


@pytest.mark.parametrize("same_size", [False, True])
def test_changed_incoming_fails_before_destination_creation(
    tmp_path: Path, same_size: bool,
) -> None:
    manifest, _local, incoming, destination = _fixture(tmp_path)
    path = incoming / str(manifest["files"][0]["remote_relative_path"])
    path.write_bytes(b"X" * path.stat().st_size if same_size else b"longer-than-bound")
    with pytest.raises(ValueError, match="binding mismatch"):
        STAGING.stage_inputs(manifest, incoming, destination)
    assert not os.path.lexists(destination)


def test_manifest_rejects_traversal(tmp_path: Path) -> None:
    manifest, _local, _incoming, destination = _fixture(tmp_path)
    manifest["files"][0]["remote_relative_path"] = "../escape"
    manifest["files"][0]["remote_path"] = str(destination.parent / "escape")
    with pytest.raises(ValueError, match="unsafe remote relative"):
        STAGING.validate_manifest(manifest)


def test_incoming_symlink_is_rejected_before_copy(tmp_path: Path) -> None:
    manifest, _local, incoming, destination = _fixture(tmp_path)
    row = manifest["files"][0]
    path = incoming / str(row["remote_relative_path"])
    target = tmp_path / "outside"
    target.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(ValueError, match="non-regular staged input"):
        STAGING.stage_inputs(manifest, incoming, destination)
    assert not os.path.lexists(destination)


def test_existing_destination_is_never_overwritten(tmp_path: Path) -> None:
    manifest, _local, incoming, destination = _fixture(tmp_path)
    destination.mkdir()
    sentinel = destination / "sentinel"
    sentinel.write_text("preserve")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        STAGING.stage_inputs(manifest, incoming, destination)
    assert sentinel.read_text() == "preserve"


def test_local_symlink_requires_explicit_permission_and_exact_resolution(tmp_path: Path) -> None:
    manifest, _local, _incoming, _destination = _fixture(tmp_path)
    row = manifest["files"][0]
    source = Path(str(row["local_path"]))
    target = source.with_suffix(".target")
    source.rename(target)
    source.symlink_to(target)
    row["local_resolved_path"] = str(target.resolve())
    with pytest.raises(ValueError, match="symlink input rejected"):
        STAGING.verify_local_sources(manifest)
    row["local_symlink_allowed"] = True
    assert STAGING.verify_local_sources(manifest)["verified"] is True
    row["local_resolved_path"] = str(tmp_path / "wrong-target")
    with pytest.raises(ValueError, match="resolution changed"):
        STAGING.verify_local_sources(manifest)


def test_exact_tree_rejects_unexpected_file(tmp_path: Path) -> None:
    manifest, _local, incoming, _destination = _fixture(tmp_path)
    (incoming / "unexpected").write_bytes(b"extra")
    with pytest.raises(ValueError, match="closure differs"):
        STAGING.verify_tree(manifest, incoming)


def test_receipt_is_exclusive(tmp_path: Path) -> None:
    manifest, _local, incoming, destination = _fixture(tmp_path)
    result = STAGING.stage_inputs(manifest, incoming, destination)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    receipt = tmp_path / "receipt.json"
    first = STAGING.write_receipt(
        receipt, manifest_path=manifest_path, manifest=manifest, host="192.222.52.111",
        destination_root=destination, result=result,
    )
    assert first["verified_files"] == 35 and first["gpu_started"] is False
    with pytest.raises(FileExistsError):
        STAGING.write_receipt(
            receipt, manifest_path=manifest_path, manifest=manifest, host="192.222.52.111",
            destination_root=destination, result=result,
        )


def test_receipt_rejects_unapproved_host(tmp_path: Path) -> None:
    manifest, _local, _incoming, destination = _fixture(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not authorized"):
        STAGING.write_receipt(
            tmp_path / "receipt.json", manifest_path=manifest_path, manifest=manifest,
            host="203.0.113.1", destination_root=destination,
            result={"files": 35, "bytes": manifest["total_bytes"]},
        )
