"""Tests for artifact atomic JSON and checksum helpers."""

from __future__ import annotations

import json
from pathlib import Path

from router.research.real_kv_transfer.artifacts import (
    build_checksum_manifest,
    sha256_bytes,
    sha256_file,
    stable_json_bytes,
    write_artifact_json,
    write_checksum_manifest,
    write_json_atomic,
)


def test_stable_json_and_atomic_write_are_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "artifact.json"

    write_json_atomic(path, {"b": 1, "a": [2, 3]})
    first = path.read_text(encoding="utf-8")
    write_json_atomic(path, {"a": [2, 3], "b": 1})
    second = path.read_text(encoding="utf-8")

    assert first == second == '{"a":[2,3],"b":1}\n'
    assert sha256_bytes(stable_json_bytes({"b": 1, "a": [2, 3]}))


def test_write_artifact_json_creates_sidecar_and_checksum_manifest(tmp_path: Path) -> None:
    artifact = tmp_path / "report.json"
    manifest = tmp_path / "checksums.json"

    write_artifact_json(artifact, {"ok": True}, checksum_manifest_path=manifest)

    assert artifact.read_text(encoding="utf-8") == '{"ok":true}\n'
    sidecar = artifact.with_name("report.json.sha256")
    assert sidecar.exists()
    assert sidecar.read_text(encoding="utf-8") == f"{sha256_file(artifact)}  report.json\n"
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert manifest_payload == {
        "algorithm": "sha256",
        "entries": [
            {
                "path": "report.json",
                "sha256": sha256_file(artifact),
                "size_bytes": artifact.stat().st_size,
            }
        ],
    }


def test_build_and_write_checksum_manifest_for_relative_paths(tmp_path: Path) -> None:
    first = tmp_path / "a.txt"
    second = tmp_path / "nested" / "b.txt"
    second.parent.mkdir()
    first.write_text("alpha", encoding="utf-8")
    second.write_text("beta", encoding="utf-8")

    manifest = build_checksum_manifest(base_dir=tmp_path, paths=(first, second))
    manifest_path = write_checksum_manifest(
        base_dir=tmp_path,
        paths=(first, second),
        manifest_path=tmp_path / "manifest.json",
    )

    assert [entry.path for entry in manifest.entries] == ["a.txt", "nested/b.txt"]
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest.to_dict()
