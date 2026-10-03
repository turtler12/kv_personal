"""Build the isolated four-file resource-smoke payload."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile


ROOT = Path(__file__).resolve().parent
REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-phi-supervised-init-receiver-v1/resource-smoke-v1"
)
FILES = ("supervised_initializer.py", "smoke_driver.py", "queue_job.py")
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, remote: Path | None = None) -> dict[str, object]:
    return {
        "path": str(path if remote is None else remote),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def build() -> dict[str, object]:
    stage = ROOT / "upload-v1"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    for name in FILES:
        shutil.copyfile(ROOT / name, stage / name)
    protocol = {
        "schema": "qwen-phi-supervised-init-resource-smoke-protocol/v1",
        "output_root": str(REMOTE / "attempt-v1/gh200"),
        "timeout_seconds": 600,
        "shape": {
            "rows": 6491,
            "input_width": 6144,
            "output_width": 6144,
            "rank": 256,
            "ridge_fraction": 0.01,
            "chunk_rows": 128,
            "seed": 2026100211,
        },
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "protected_pid": 25085,
            "minimum_free_bytes": 50 * 1024**3,
            "allocator_limit_bytes": 12 * 1024**3,
            "process_ceiling_bytes": 16 * 1024**3,
            "host_rss_ceiling_bytes": 32 * 1024**3,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "code": {
            name: binding(stage / name, REMOTE / "code-v1" / name) for name in FILES
        },
        "flags": FLAGS,
    }
    protocol_path = ROOT / "protocol-gh200-v1.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, stage / protocol_path.name)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with archive.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(
                fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT
            ) as bundle:
                for path in sorted(stage.iterdir(), key=lambda item: item.name):
                    payload = path.read_bytes()
                    info = tarfile.TarInfo(path.name)
                    info.size = len(payload)
                    info.mode = 0o644
                    info.mtime = 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    bundle.addfile(info, io.BytesIO(payload))
    manifest = {
        "schema": "qwen-phi-supervised-init-resource-smoke-upload/v1",
        "remote_directory": str(REMOTE / "code-v1"),
        "contains_tensors": False,
        "files": {path.name: binding(path) for path in sorted(stage.iterdir())},
        "protocol": binding(protocol_path),
        "archive": binding(archive),
        "flags": FLAGS,
    }
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
