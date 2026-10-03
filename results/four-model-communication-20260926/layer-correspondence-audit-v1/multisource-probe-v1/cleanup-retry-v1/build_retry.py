"""Build the additive cuBLAS-workspace cleanup retry payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-phi-multisource-probe-v1-cleanup-retry-v1"
)
FILES = (
    "multi_source_probe.py",
    "compare_probe.py",
    "queue_job.py",
    "PLAN.md",
    "sample-manifest-v1.json",
    "audit-acceptance-v1.json",
    "workspace-cache-diagnostic-v1.json",
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, remote: Path) -> dict[str, Any]:
    return {"path": str(remote), "bytes": path.stat().st_size, "sha256": sha(path)}


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    shutil.copyfile(PARENT / "sample-manifest-v1.json", ROOT / "sample-manifest-v1.json")
    shutil.copyfile(PARENT / "audit-acceptance-v1.json", ROOT / "audit-acceptance-v1.json")
    shutil.copyfile(
        PARENT / "workspace-cache-diagnostic-v1.json",
        ROOT / "workspace-cache-diagnostic-v1.json",
    )
    for name in FILES:
        shutil.copyfile(ROOT / name, stage / name)
    accepted_run = PARENT.parent / "gh200-admission-retry-v1/retrieved-v1/gh200/run-v1"
    shutil.copyfile(accepted_run / "result.json", ROOT / "result.json")
    shutil.copyfile(
        accepted_run / "FROZEN-MAPPINGS.json", ROOT / "FROZEN-MAPPINGS.json"
    )
    protocol = json.loads((PARENT / "protocol-gh200-v1.json").read_text())
    protocol["output_root"] = str(REMOTE / "attempt-v1/gh200")
    protocol["code"] = {
        name: binding(stage / name, REMOTE / f"code-v1/{name}") for name in FILES
    }
    protocol["postprocessor"] = protocol["code"]["compare_probe.py"]
    failed_run = PARENT / "retrieved-v1/gh200/run-v1"
    old_remote = Path(
        "/home/ubuntu/model-mesh-20260926/"
        "qwen-phi-multisource-probe-v1-output-retry-v1/attempt-v1/gh200/run-v1"
    )
    protocol["cleanup_failure"] = binding(
        failed_run / "cleanup.json", old_remote / "cleanup.json"
    )
    protocol["failed_execution"] = binding(
        failed_run / "FAILED.json", old_remote / "FAILED.json"
    )
    protocol_path = ROOT / "protocol-gh200-v1.json"
    write(protocol_path, protocol)
    shutil.copyfile(protocol_path, stage / protocol_path.name)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE / "code-v1"),
        "files": {
            path.name: binding(path, REMOTE / f"code-v1/{path.name}")
            for path in sorted(stage.iterdir())
        },
        "contains_tensors": False,
        **FLAGS,
    }
    write(ROOT / "upload-manifest-v1.json", manifest)
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(json.dumps({
        "protocol_sha256": sha(protocol_path),
        "manifest_sha256": sha(ROOT / "upload-manifest-v1.json"),
        "archive_sha256": sha(ROOT / "code-config-data-v1.tar.gz"),
        "files": len(manifest["files"]),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
