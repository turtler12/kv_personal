"""Build the prospective memory-lifetime probe bundle; never dispatch it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
RETRY = ROOT.parent
REMOTE_STUDY = Path("/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1")
REMOTE_RETRY_CODE = REMOTE_STUDY / "retry-v2/code-v1"
REMOTE_FAILED_RUN = REMOTE_STUDY / "attempt-v2/h100/run-v1"
REMOTE_CODE = REMOTE_STUDY / "retry-v2/memory-lifetime-probe-v1/code-v1"
REMOTE_OUTPUT = REMOTE_STUDY / "retry-v2/memory-lifetime-probe-v1/attempt-v1/h100"
LOCAL_RUN = RETRY / "retrieved-v1/h100/run-v1"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(local: Path, remote: Path) -> dict[str, Any]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


def main() -> None:
    original = json.loads((RETRY / "protocol-h100-v2.json").read_text())
    stage = ROOT / "upload-v1"
    if stage.exists():
        raise ValueError("probe bundle already exists; preserve immutable drafts")
    stage.mkdir()
    for name in ("memory_probe.py", "PLAN.md"):
        shutil.copyfile(ROOT / name, stage / name)
    probe_binding = bind(stage / "memory_probe.py", REMOTE_CODE / "memory_probe.py")
    protocol = {
        "schema": "phi-granite-memory-lifetime-probe-protocol/v1",
        "seed": 2026100103,
        "updates": 16,
        "replay_updates": 15,
        "sample_interval_seconds": 0.01,
        "abort_margin_bytes": int(42.5 * (1 << 30)),
        "timeout_seconds": 600,
        "cuda": original["cuda"],
        "lock": original["lock"],
        "runtime_versions": original["runtime_versions"],
        "output_root": str(REMOTE_OUTPUT),
        "code": {"probe": probe_binding},
        "original_protocol": bind(RETRY / "protocol-h100-v2.json", REMOTE_RETRY_CODE / "protocol-h100-v2.json"),
        "original_driver": original["code"]["driver"],
        "data": original["data"],
        "manifest": original["manifest"],
        "captures": bind(LOCAL_RUN / "source/captures.json", REMOTE_FAILED_RUN / "source/captures.json"),
        "step0": json.loads((LOCAL_RUN / "recipient/training/step-00000.json").read_text()),
        "initialization_report": bind(LOCAL_RUN / "initialization_scratch/initialization-report.json", REMOTE_FAILED_RUN / "initialization_scratch/initialization-report.json"),
        "solver_validation": bind(LOCAL_RUN / "recipient/training/cuda-ridge-validation.json", REMOTE_FAILED_RUN / "recipient/training/cuda-ridge-validation.json"),
        "adapter_manifest": bind(LOCAL_RUN / "recipient/training/adapter-before.json", REMOTE_FAILED_RUN / "recipient/training/adapter-before.json"),
        "original_updates": bind(LOCAL_RUN / "recipient/training/updates.jsonl", REMOTE_FAILED_RUN / "recipient/training/updates.jsonl"),
        "training_authorized": True,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    protocol_path = stage / "memory-protocol-v1.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, ROOT / protocol_path.name)
    files = [bind(path, REMOTE_CODE / path.name) for path in sorted(stage.iterdir())]
    manifest = {
        "schema": "phi-granite-memory-lifetime-probe-bundle/v1",
        "files": files,
        "physical_step0_uploaded": False,
        "source_tensors_uploaded": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    archive = ROOT / "code-config-plan-v1.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for path in sorted(stage.iterdir()):
            stream.add(path, arcname=path.name, recursive=False)
    print(json.dumps({"protocol": bind(protocol_path, REMOTE_CODE / protocol_path.name), "archive": bind(archive, REMOTE_STUDY / archive.name), "files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
