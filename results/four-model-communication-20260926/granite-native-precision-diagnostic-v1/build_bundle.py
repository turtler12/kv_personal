"""Freeze explicitly scoped H100 diagnostic code/config/public evaluation cases."""

from pathlib import Path
import hashlib
import json
import shutil
import tarfile

ROOT = Path(__file__).resolve().parent
REMOTE = "/home/ubuntu/model-mesh-20260926/granite-native-precision-diagnostic-v1-preflight-retry-v2"
CODE = [
    "precision_driver.py",
    "precision_metrics.py",
    "roster_runtime.py",
    "mesh_rendering.py",
    "mesh_architectures.py",
    "transfer_runtime.py",
    "continuation_scoring.py",
]
FILES = CODE + ["queue_job.py", "PLAN.md", "cases-v1.json"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def binding(p):
    return {
        "path": f"{REMOTE}/code-v1/{p.name}",
        "bytes": p.stat().st_size,
        "sha256": sha(p),
    }


def main():
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name in FILES:
        shutil.copyfile(ROOT / name, stage / name)
    data = json.loads((stage / "cases-v1.json").read_text())
    protocol = {
        "schema": "granite-native-precision-diagnostic-protocol/v1",
        "seed": 2026100118,
        "worker": "h100",
        "output": f"{REMOTE}/attempt-v1/h100/run-v1",
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068,
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 30718008,
        },
        "minimum_free_bytes": 50 * 1024**3,
        "allocator_limit_bytes": 44 * 1024**3,
        "process_ceiling_bytes": 48 * 1024**3,
        "queue_timeout_seconds": 3600,
        "runtime_timeout_seconds": 3600,
        "code": {n: binding(stage / n) for n in CODE},
        "data": binding(stage / "cases-v1.json"),
        "plan": binding(stage / "PLAN.md"),
        "model": data["edges"]["phi3_to_granite"]["target_model_spec"],
        **{
            k: False
            for k in [
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            ]
        },
    }
    p = ROOT / "protocol-h100-v1.json"
    p.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(p, stage / p.name)
    manifest = {
        "schema": "granite-precision-upload/v1",
        "remote_directory": f"{REMOTE}/code-v1",
        "contains_tensors": False,
        "files": {p.name: binding(p) for p in sorted(stage.iterdir())},
    }
    (ROOT / "upload-manifest-v1.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for p in sorted(stage.iterdir()):
            archive.add(p, arcname=p.name, recursive=False)
    print(
        json.dumps(
            {
                "files": len(manifest["files"]),
                "manifest_sha256": sha(ROOT / "upload-manifest-v1.json"),
                "archive_sha256": sha(ROOT / "code-config-data-v1.tar.gz"),
                "protocol_sha256": sha(ROOT / "protocol-h100-v1.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
