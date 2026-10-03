"""Build an isolated retry changing only launch environment and remote roots."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PARENT_UPLOAD = PARENT / "upload-v1"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/qwen-phi-latent-bottleneck-probe-v1-cublas-retry-v1/code-v1")
OUTPUT = "/home/ubuntu/model-mesh-20260926/qwen-phi-latent-bottleneck-probe-v1-cublas-retry-v1/attempt-v1/gh200"


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            value.update(block)
    return value.hexdigest()


def bound(path: Path, remote: Path | None = None) -> dict[str, Any]:
    return {"path": str(remote or path), "bytes": path.stat().st_size, "sha256": sha(path)}


def write_json(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        stream.flush()
    temporary.replace(path)


def normalized(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def build() -> dict[str, Any]:
    parent_protocol_path = PARENT / "protocol-gh200-v1.json"
    parent_protocol = json.loads(parent_protocol_path.read_text())
    upload = HERE / "upload-v1"
    if upload.exists():
        shutil.rmtree(upload)
    shutil.copytree(PARENT_UPLOAD, upload)
    shutil.copyfile(HERE / "queue_job.py", upload / "queue_job.py")
    protocol = json.loads(json.dumps(parent_protocol))
    protocol["output_root"] = OUTPUT
    for group in ("code", "inputs"):
        for record in protocol[group].values():
            name = Path(record["path"]).name
            record.update(bound(upload / name, REMOTE / name))
    protocol_path = HERE / "protocol-gh200-v1.json"
    write_json(protocol_path, protocol)
    shutil.copyfile(protocol_path, upload / protocol_path.name)
    archive = HERE / "code-config-data-v1.tar.gz"
    with tempfile.NamedTemporaryFile("wb", dir=HERE, delete=False) as raw:
        temporary = Path(raw.name)
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as stream:
                for path in sorted(upload.iterdir()):
                    stream.add(path, arcname=path.name, filter=normalized)
    temporary.replace(archive)
    manifest = {
        "schema": "qwen-phi-latent-bottleneck-probe-cublas-retry-upload/v1",
        "original_protocol": bound(parent_protocol_path),
        "delta": {"cublas_workspace_config": ":4096:8", "science_changed": False,
                  "runtime_changed": False, "inputs_changed": False},
        "protocol": bound(protocol_path), "archive": bound(archive),
        "files": {path.name: bound(path) for path in sorted(upload.iterdir())},
    }
    manifest_path = HERE / "upload-manifest-v1.json"
    write_json(manifest_path, manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
