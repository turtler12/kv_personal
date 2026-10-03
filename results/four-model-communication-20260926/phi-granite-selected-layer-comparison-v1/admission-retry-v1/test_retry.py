from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any

import build_retry as subject


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"path", "bytes", "sha256"}:
            name = Path(value["path"]).name
            old = subject.BASE_STAGE / name
            return {"path": f"{subject.OLD_REMOTE}/code-v1/{name}",
                    "bytes": old.stat().st_size, "sha256": digest(old)}
        return {key: restore(item) for key, item in value.items()}
    if isinstance(value, list):
        return [restore(item) for item in value]
    if isinstance(value, str):
        return value.replace(subject.NEW_REMOTE, subject.OLD_REMOTE)
    return value


def test_retry_changes_only_output_constant_and_hash_bound_paths() -> None:
    old_pilot = (subject.BASE_STAGE / "pilot_driver.py").read_text()
    new_pilot = (subject.STAGE / "pilot_driver.py").read_text()
    assert new_pilot.replace(subject.NEW_REMOTE, subject.OLD_REMOTE) == old_pilot
    old = json.loads((subject.BASE_STAGE / "protocol-h100-v1.json").read_text())
    new = json.loads((subject.STAGE / "protocol-h100-v1.json").read_text())
    assert restore(new) == old
    changed = [path.name for path in subject.STAGE.iterdir() if path.is_file()
               and digest(path) != digest(subject.BASE_STAGE / path.name)]
    assert sorted(changed) == ["pilot_driver.py", "protocol-h100-v1.json"]


def test_archive_exactly_replays_manifest_without_tensors_or_symlinks() -> None:
    manifest = json.loads((subject.ROOT / "upload-manifest-v1.json").read_text())
    assert manifest["remote_directory"] == subject.NEW_REMOTE + "/code-v1"
    assert manifest["contains_tensors"] is False
    with tarfile.open(subject.ROOT / "code-config-data-v1.tar.gz", "r:gz") as archive:
        members = archive.getmembers()
        assert [member.name for member in members] == sorted(manifest["files"])
        assert all(member.isfile() and not member.issym() and not member.islnk()
                   for member in members)
        for member in members:
            stream = archive.extractfile(member)
            assert stream is not None
            raw = stream.read()
            record = manifest["files"][member.name]
            assert len(raw) == record["bytes"]
            assert hashlib.sha256(raw).hexdigest() == record["sha256"]


def test_local_preflight_is_cpu_only_and_bound_to_retry_protocol() -> None:
    receipt = json.loads((subject.ROOT / "local-preflight-v1.json").read_text())
    assert receipt == {
        "schema": "selected-layer-cpu-preflight/v1",
        "input_protocol_sha256": digest(subject.ROOT / "protocol-h100-v1.json"),
        "local_path_relocation_only": True, "train_cases": 2048, "dev_cases": 64,
        "initialization_cases": 16, "cuda_initialized": False, "gpu_started": False,
    }
