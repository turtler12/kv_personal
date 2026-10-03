"""Collect metadata only from the completed GH200 audit admission retry."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from typing import Any


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))

import operate as original_operator  # noqa: E402

import operate_retry as retry_operator  # noqa: E402


MAX_METADATA_BYTES = 160 * 1024 * 1024
REMOTE_PARENT = original_operator.REMOTE_ROOT / "attempt-v2" / "gh200"
DESTINATION = HERE / "retrieved-v1" / "gh200"
ALLOWED_SUFFIXES = {".json", ".jsonl", ".log"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect() -> dict[str, Any]:
    closure = retry_operator.local_closure()
    original_operator._verify_remote("gh200", closure["manifest_sha256"])
    retry_operator._verify_retry(closure)
    script = r'''
import pathlib,sys,tarfile
parent=pathlib.Path(sys.argv[1]);limit=int(sys.argv[2])
exit_path=parent/'exit.json';run=parent/'run-v1'
if not exit_path.is_file() or not (run/'DONE.json').is_file() or (run/'FAILED.json').exists():
 raise RuntimeError('retry is not a successful terminal run')
allowed={'.json','.jsonl','.log'};files=[]
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in retry output tree')
 if path.is_file() and path.suffix in allowed and 'samples' not in path.relative_to(parent).parts:
  files.append(path)
total=sum(path.stat().st_size for path in files)
if total>limit: raise RuntimeError('metadata exceeds collection bound')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
 for path in files: archive.add(path,arcname=str(path.relative_to(parent)),recursive=False)
'''
    result = original_operator._remote_python(
        "gh200",
        script,
        [str(REMOTE_PARENT), str(MAX_METADATA_BYTES)],
        timeout=600,
        binary=True,
    )
    payload = result.stdout
    if not isinstance(payload, bytes) or len(payload) > MAX_METADATA_BYTES:
        raise RuntimeError("compressed metadata archive exceeds collection bound")
    DESTINATION.mkdir(parents=True, exist_ok=False)
    archive_path = DESTINATION / "metadata.tar.gz"
    archive_path.write_bytes(payload)
    bindings: dict[str, dict[str, Any]] = {}
    expanded_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive.getmembers():
            relative = Path(member.name)
            if (
                not member.isfile()
                or relative.is_absolute()
                or ".." in relative.parts
                or "samples" in relative.parts
                or relative.suffix not in ALLOWED_SUFFIXES
            ):
                raise RuntimeError(f"unsafe collected member: {member.name}")
            expanded_bytes += member.size
            if expanded_bytes > MAX_METADATA_BYTES:
                raise RuntimeError("expanded metadata exceeds collection bound")
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"unreadable collected member: {member.name}")
            data = source.read()
            target = DESTINATION / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
            bindings[member.name] = {"bytes": len(data), "sha256": _sha256(data)}
    receipt = {
        "schema": "layer-audit-gh200-admission-retry-metadata-retrieval/v1",
        "worker": "gh200",
        "remote_parent": str(REMOTE_PARENT),
        "protocol_sha256": closure["protocol_sha256"],
        "original_manifest_sha256": closure["manifest_sha256"],
        "archive_sha256": _sha256(payload),
        "archive_bytes": len(payload),
        "expanded_bytes": expanded_bytes,
        "contains_tensors": False,
        "files": bindings,
        "quality_certified": False,
        "qualification_allowed": False,
        "promotion_allowed": False,
    }
    (DESTINATION / "retrieval-receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    return receipt


if __name__ == "__main__":
    print(json.dumps(collect(), sort_keys=True))
