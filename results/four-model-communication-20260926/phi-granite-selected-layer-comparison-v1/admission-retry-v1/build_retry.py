"""Rebind the accepted candidate-v3 payload to an isolated admission retry path."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
BASE = STUDY / "candidate-v3"
BASE_STAGE = BASE / "upload-v1"
STAGE = ROOT / "upload-v1"
OLD_REMOTE = "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-comparison-v1"
NEW_REMOTE = OLD_REMOTE + "-admission-retry-v1"
FLAGS = {
    "quality_certified": False, "qualification_allowed": False,
    "route_qualified": False, "promotion_allowed": False, "winner_selected": False,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": f"{NEW_REMOTE}/code-v1/{path.name}",
            "bytes": path.stat().st_size, "sha256": sha(path)}


def rebind(record: Any) -> Any:
    if isinstance(record, dict):
        if set(record) == {"path", "bytes", "sha256"}:
            return binding(STAGE / Path(str(record["path"])).name)
        return {key: rebind(value) for key, value in record.items()}
    if isinstance(record, list):
        return [rebind(value) for value in record]
    if isinstance(record, str):
        return record.replace(OLD_REMOTE, NEW_REMOTE)
    return record


def main() -> None:
    if STAGE.exists():
        raise FileExistsError(STAGE)
    STAGE.mkdir()
    for source in sorted(BASE_STAGE.iterdir()):
        if source.is_file():
            shutil.copyfile(source, STAGE / source.name)
    pilot = STAGE / "pilot_driver.py"
    source = pilot.read_text()
    old_output = OLD_REMOTE + "/attempt-v1/h100"
    new_output = NEW_REMOTE + "/attempt-v1/h100"
    if source.count(old_output) != 1:
        raise ValueError("accepted pilot output constant changed")
    pilot.write_text(source.replace(old_output, new_output))

    protocol_path = STAGE / "protocol-h100-v1.json"
    old_protocol = json.loads((BASE_STAGE / protocol_path.name).read_text())
    protocol = rebind(old_protocol)
    protocol["output_root"] = new_output
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, ROOT / protocol_path.name)

    files = {path.name: binding(path) for path in sorted(STAGE.iterdir()) if path.is_file()}
    manifest = {"schema": "selected-layer-upload/v1",
                "remote_directory": NEW_REMOTE + "/code-v1",
                "contains_tensors": False, "files": files, **FLAGS}
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in sorted(STAGE.iterdir()):
            if path.is_file():
                archive.add(path, arcname=path.name, recursive=False)

    changed = [name for name in files if sha(STAGE / name) != sha(BASE_STAGE / name)]
    if changed != ["pilot_driver.py", "protocol-h100-v1.json"]:
        raise ValueError(f"retry payload delta changed: {changed}")
    delta = {
        "schema": "phi-granite-selected-layer-admission-retry-delta/v1",
        "base_candidate": "candidate-v3", "base_protocol_sha256": sha(BASE / "protocol-h100-v1.json"),
        "base_archive_sha256": sha(BASE / "code-config-data-v1.tar.gz"),
        "old_remote_root": OLD_REMOTE, "new_remote_root": NEW_REMOTE,
        "changed_staged_files": changed,
        "scientific_contract_changed": False, "payload_file_count": len(files),
        "protocol_sha256": sha(protocol_path), "manifest_sha256": sha(manifest_path),
        "archive_sha256": sha(archive_path), "uploaded": False, "gpu_started": False,
        **FLAGS,
    }
    (ROOT / "delta-evidence-v1.json").write_text(
        json.dumps(delta, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(delta, sort_keys=True))


if __name__ == "__main__":
    main()
