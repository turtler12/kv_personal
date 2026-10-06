"""One additive retry of the unchanged auditor after exact public-byte recovery."""

from pathlib import Path
import hashlib
import json
import os
import stat
import types

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
AUDITOR = STUDY / "availability-audit-v1/prepare_availability.py"
AUDITOR_SHA256 = "a63d6a68c185eb4506696a9a071857574da60d4172fa4e59d87b87fc953be666"
REQUIRED = {
    "availability-audit-v1/code-review-v1.json": "8a788a187541619475a8406ae657aad47866f7a6d99dd7df903eae82e08160b1",
    "availability-audit-v1/execution-failure-v1/evidence.json": "2e47d6f7c581a24e971008ffd8abbc6094d54cd90898431ec3cf19c136092431",
    "public-dependency-restoration-v1.json": "dbe0322e0c4fd2339ee24edb576b437856e0eecc06ccc09ecf72002f148c8d06",
    "selector-seed-independent-review-v1.json": "b961a677c57e6ed782229abf1d1d3a071215cbe5066061dcf7e138001eaa9e29",
}


def read_exact(path: Path, digest: str) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"regular prerequisite missing: {path}")
        chunks = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
        current = path.lstat()
        def identity(s):
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns
        if (
            stat.S_ISLNK(current.st_mode)
            or identity(before) != identity(after)
            or identity(after) != identity(current)
        ):
            raise ValueError(f"prerequisite changed during read: {path}")
        raw = b"".join(chunks)
        if len(raw) != after.st_size:
            raise ValueError(f"prerequisite read length changed: {path}")
    finally:
        os.close(descriptor)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"prerequisite changed: {path}")
    return raw


def run() -> dict:
    raw = read_exact(AUDITOR, AUDITOR_SHA256)
    for name, digest in REQUIRED.items():
        read_exact(STUDY / name, digest)
    module = types.ModuleType("h_primary_capacity_reviewed_recovery_auditor")
    module.__file__ = str(AUDITOR)
    exec(compile(raw, str(AUDITOR), "exec"), module.__dict__)
    return module.run(
        output=ROOT / "availability-audit-v1.json",
        failure=ROOT / "availability-audit-failure-v1.json",
        claim=ROOT / "availability-audit-v1.claim",
    )


if __name__ == "__main__":
    value = run()
    print(
        json.dumps(
            {
                "schema": value["schema"],
                "state": value["state"],
                "payload_sha256": value["payload_sha256"],
                "counts": value["counts"],
                "quality_certified": False,
            },
            sort_keys=True,
        )
    )
