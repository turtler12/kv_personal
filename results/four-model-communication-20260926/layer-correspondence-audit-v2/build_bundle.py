"""Freeze a small explicit code/config/public-evaluation payload; no tensors."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile

ROOT = Path(__file__).resolve().parent
REMOTE = "/home/ubuntu/model-mesh-20260926/layer-correspondence-audit-v2-retry-v1"
FILES = ["audit_driver.py", "layer_metrics.py", "mesh_architectures.py", "mesh_rendering.py",
         "transfer_runtime.py", "roster_runtime.py", "continuation_scoring.py", "queue_job.py",
         "PLAN.md", "cases-v1.json"]
HOSTS = {
    "h100": {"host": "192.222.52.111", "edge": "phi3_to_granite", "protected_pid": 68068,
             "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e", "lock_inode": 30718008},
    "gh200": {"host": "192.222.58.253", "edge": "qwen3_to_phi3", "protected_pid": 25085,
              "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109", "lock_inode": 19190451},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path, remote):
    return {"path": str(remote), "bytes": path.stat().st_size, "sha256": sha(path)}


def main():
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name in FILES:
        shutil.copyfile(ROOT / name, stage / name)
    for worker, spec in HOSTS.items():
        protocol = {"schema": "layer-correspondence-audit-protocol/v1", "worker": worker,
            "host": spec["host"], "edge": spec["edge"], "gpu_uuid": spec["gpu_uuid"],
            "protected_pid": spec["protected_pid"], "output": f"{REMOTE}/attempt-v1/{worker}/run-v1",
            "lock": {"path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
                     "device": 64769, "inode": spec["lock_inode"]},
            "minimum_free_bytes": 50 * 1024**3, "allocator_limit_bytes": 44 * 1024**3,
            "process_ceiling_bytes": 48 * 1024**3, "queue_timeout_seconds": 4 * 3600,
            "runtime_timeout_seconds": 2 * 3600,
            "code": {n: binding(stage / n, f"{REMOTE}/code-v1/{n}") for n in FILES if n != "cases-v1.json"},
            "data": binding(stage / "cases-v1.json", f"{REMOTE}/code-v1/cases-v1.json"),
            **{k: False for k in ("quality_certified", "qualification_allowed", "route_qualified",
                                  "promotion_allowed", "winner_selected")}}
        path = ROOT / f"protocol-{worker}-v1.json"
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
        shutil.copyfile(path, stage / path.name)
    manifest = {"schema": "layer-audit-upload/v1", "remote_directory": f"{REMOTE}/code-v1",
                "files": {p.name: binding(p, f"{REMOTE}/code-v1/{p.name}")
                          for p in sorted(stage.iterdir())}, "contains_tensors": False}
    (ROOT / "upload-manifest-v1.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as tar:
        for p in sorted(stage.iterdir()):
            tar.add(p, arcname=p.name, recursive=False)
    print(json.dumps({"archive_sha256": sha(ROOT / "code-config-data-v1.tar.gz"),
                      "manifest_sha256": sha(ROOT / "upload-manifest-v1.json"),
                      "files": len(manifest["files"])}))


if __name__ == "__main__":
    main()
