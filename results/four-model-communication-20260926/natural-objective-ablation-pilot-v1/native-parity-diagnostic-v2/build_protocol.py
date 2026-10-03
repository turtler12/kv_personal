"""Build the prospective one-case GH200 native parity diagnostic bundle."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "native-parity-diagnostic-v1" / "upload-v1"))
parity_probe = importlib.import_module("parity_probe")


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
SCALE = STUDY.parent / "natural-scale-pilot-v1"
REMOTE_STUDY = Path("/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1")
REMOTE = REMOTE_STUDY / "native-parity-diagnostic-v2"
REUSED = {
    "base_driver.py": SCALE / "base_driver.py",
    "transfer_runtime.py": SCALE / "transfer_runtime.py",
    "continuation_scoring.py": SCALE / "continuation_scoring.py",
    "roster_runtime.py": SCALE / "roster_runtime.py",
    "resource_guard.py": SCALE / "resource_guard.py",
    "mesh_rendering.py": SCALE / "mesh_rendering.py",
    "mesh_architectures.py": SCALE / "mesh_architectures.py",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, Any]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


def main() -> None:
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name in ("parity_probe.py", "PLAN.md"):
        shutil.copyfile(ROOT / name, stage / name)
    for name, source in REUSED.items():
        shutil.copyfile(source, stage / name)
    shutil.copyfile(SCALE / "roster-manifest-v1.json", stage / "roster-manifest-v1.json")
    shutil.copyfile(STUDY / "cases-v1.json", stage / "cases-v1.json")

    old = json.loads((STUDY / "protocol-gh200-v1.json").read_text())
    retrieved = STUDY / "retrieved-v1/gh200/run-v1"
    failed = retrieved / "FAILED.json"
    stage_error = retrieved / "recipient/stage-error.json"
    prior = STUDY / "native-parity-diagnostic-v1/retrieved-v1/run-v1"
    code = {key: binding(stage / name, REMOTE / "code-v1" / name)
            for key, name in parity_probe.CODE_FILES.items()}
    protocol = {
        "schema": parity_probe.SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100105,
        "case_id": parity_probe.CASE_ID,
        "article_sha256": parity_probe.ARTICLE_SHA256,
        "repeat_count": parity_probe.REPEAT_COUNT,
        "model_alias": "phi3",
        "model_artifact_manifest_sha256": parity_probe.MODEL_ARTIFACT_SHA256,
        "checkpoint_load_dtype": "float16",
        "execution_dtype": "float32",
        "attention": "eager",
        "scored_tokens": 64,
        "timeout_seconds": 600,
        "cuda": old["cuda"],
        "lock": old["lock"],
        "runtime_versions": old["runtime_versions"],
        "code": code,
        "manifest": binding(stage / "roster-manifest-v1.json",
                            REMOTE / "code-v1/roster-manifest-v1.json"),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "original_protocol": binding(
            STUDY / "protocol-gh200-v1.json", REMOTE_STUDY / "code-v1/protocol-gh200-v1.json"),
        "failed_evidence": [
            binding(failed, REMOTE_STUDY / "attempt-v1/gh200/run-v1/FAILED.json"),
            binding(stage_error,
                    REMOTE_STUDY / "attempt-v1/gh200/run-v1/recipient/stage-error.json"),
        ],
        "prior_packaging_failure": [
            binding(prior / "FAILED.json", REMOTE_STUDY /
                    "native-parity-diagnostic-v1/run-v1/FAILED.json"),
            binding(prior / "stage-error.json", REMOTE_STUDY /
                    "native-parity-diagnostic-v1/run-v1/stage-error.json"),
        ],
        "output_root": str(REMOTE / "run-v1"),
        "training_authorized": False,
        "adapter_access_allowed": False,
        "checkpoint_access_allowed": False,
        "quality_certified": False,
        "promotion_allowed": False,
        "precision_or_kernel_variation_authorized": False,
    }
    protocol_path = stage / "protocol-gh200-v1.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, ROOT / "protocol-gh200-v1.json")
    inventory = [binding(path, REMOTE / "code-v1" / path.name)
                 for path in sorted(stage.iterdir())]
    (ROOT / "upload-manifest-v1.json").write_text(json.dumps({
        "scope": "one frozen validation case, exact native repeat diagnostic",
        "files": inventory,
        "training_authorized": False,
        "adapter_or_checkpoint_payload_included": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }, indent=2, sort_keys=True) + "\n")
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)


if __name__ == "__main__":
    main()
