"""Dispatch the reviewed, one-shot CPU endpoint inspection; no tensor transport."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
REMOTE = "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/paired-training-v1"
DEST = REMOTE + "/endpoint-recovery-v1"
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
HOST = "ubuntu@192.222.52.111"
SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "StrictHostKeyChecking=yes",
]
PINS = {
    "inspect_endpoints_cpu.py": "829e99906fd4bc238c3f82b9f33d4e60f59faa64d861b3c2bdecb71479b824e9",
    "RECOVERY-PLAN.md": "238af854078361de5faa125cbaba0991cdab99a5922ee8c3cad6cb26c5e59f25",
    "recovery-plan-review-v1.json": "190b79ff5e39e576df0a12c0b2fc640bfeeeed5064128fdbae3fb0487feb31b0",
    "inspection-code-review-v1.json": "5a8f701c96b47ab9d611cc5231c6c3e75e563cc0834b6e37010b5cf399bf9380",
    "metadata-validator-review-v1.json": "40e17064956282f7136257f2d8dc247d554d22a46b88a71f9c24c461aa370722",
    "metadata-validation-result-v1.json": "977cb7da6a140ad03b6768525c948da67be9f7db51cb4a9c1a89cd45be93d888",
    "failure-evidence-v1.json": "6f407222e3b775d5a82afbb00791341f2a920de8d5c828c01cf28897afe79b5a",
}
EXTRA_PINS = {
    "test_inspect_endpoints_cpu.py": "cd125b441f72f99fc84a91c3d8a6d8830551f02656d5a93f351dd31b9563ffff",
    "validate_evidence.py": "6035799adade2203ed7347d3572caa05ebae87b0b85e93f2b9860678522a4910",
    "test_validate_evidence.py": "d6538c55f168134cf1ba78ccd0881c400acb0cfe39e8f35e75cee208f8d7d34c",
}
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "promotion_allowed",
        "route_qualified",
        "winner_selected",
    ),
    False,
)


def require(value: Any, message: str) -> None:
    if not value:
        raise ValueError(message)


def encoded(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def binding(path: str | Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    require(stat.S_ISREG(value.st_mode), "nonregular metadata")
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def snapshot(path: Path, digest: str | None = None) -> dict[str, Any]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = identity(os.fstat(fd))
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        require(
            before == identity(os.fstat(fd)) == identity(path.lstat()),
            "metadata changed during snapshot",
        )
        value = binding(path, raw)
        require(
            digest is None or value["sha256"] == digest,
            "metadata digest changed: " + str(path),
        )
        return {"path": path, "raw": raw, "binding": value, "identity": before}
    finally:
        os.close(fd)


def unchanged(snapshots: list[dict[str, Any]]) -> None:
    for row in snapshots:
        require(
            identity(row["path"].lstat()) == row["identity"],
            "metadata replaced before dispatch",
        )


def archive_bytes(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        for name, raw in sorted(files.items()):
            require(Path(name).name == name, "invalid archive member")
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            member.mode = 0o600
            archive.addfile(member, io.BytesIO(raw))
    return out.getvalue()


def prepare(root: Path = ROOT) -> dict[str, Any]:
    snapshots = []
    staged = {}
    for name, digest in {**PINS, **EXTRA_PINS}.items():
        path = root.parent / name if name == "failure-evidence-v1.json" else root / name
        row = snapshot(path, digest)
        snapshots.append(row)
        if name in PINS:
            staged[name] = row["raw"]
    producer = snapshot(
        root.parent / "upload-v1/training_phase.py",
        "e830c74c811d2f6bca47c46929385396eb49a3122b6ffa5454d9635526f5ac4c",
    )
    config = snapshot(
        root.parent / "upload-v1/protocol-h100-v1.json",
        "49fe33b8314f3b9f5eea1878af8ed9587f415f7ac3c39363e7d591c2ec25a2eb",
    )
    snapshots.extend((producer, config))
    failure = json.loads(staged["failure-evidence-v1.json"])
    validation = json.loads(staged["metadata-validation-result-v1.json"])
    names = {
        "inspection_code": "inspect_endpoints_cpu.py",
        "plan": "RECOVERY-PLAN.md",
        "plan_review": "recovery-plan-review-v1.json",
        "inspection_review": "inspection-code-review-v1.json",
        "metadata_review": "metadata-validator-review-v1.json",
        "metadata_validation": "metadata-validation-result-v1.json",
        "failure_evidence": "failure-evidence-v1.json",
    }
    request = {
        "schema": "olmo-granite-two-source-gate-endpoint-inspection-request/v1",
        "config": binding(REMOTE + "/code-v1/protocol-h100-v1.json", config["raw"]),
        "producer": binding(REMOTE + "/code-v1/training_phase.py", producer["raw"]),
        **{
            key: binding(DEST + "/code-v1/" + name, staged[name])
            for key, name in names.items()
        },
        "failure_files": failure["files"],
        "endpoint_stats": {
            Path(row["path"]).parent.name: row
            for row in failure["tensor_stat_inventory"]
        },
        "original_phase_returncode": 1,
        "metadata_validated": True,
        "source_stats_sha256": hashlib.sha256(
            json.dumps(
                sorted(
                    validation["source_stat_identities"], key=lambda row: row["path"]
                ),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        "historical_checkpoint_stats": {
            row["path"]: row
            for row in (
                validation["initialized_checkpoint_stat"],
                validation["seeded_control_checkpoint_stat"],
            )
        },
        "flags": FLAGS,
    }
    # Reuse the approved inspector's exact prerequisite validator, reading only cached bytes.
    namespace: dict[str, Any] = {
        "__name__": "dispatch_prerequisites",
        "__file__": str(root / "inspect_endpoints_cpu.py"),
    }
    exec(
        compile(staged["inspect_endpoints_cpu.py"], namespace["__file__"], "exec"),
        namespace,
    )
    namespace["snapshot"] = lambda path, expected: staged[Path(path).name]
    namespace["verify_request"](request)
    staged["request-v1.json"] = encoded(request)
    archive = archive_bytes(staged)
    return {
        "snapshots": snapshots,
        "request": request,
        "files": {
            name: binding(DEST + "/code-v1/" + name, raw)
            for name, raw in staged.items()
        },
        "archive": archive,
        "archive_binding": binding(DEST + "/code-payload-v1.tar.gz", archive),
    }


REMOTE_INSTALL = r"""
import hashlib,io,json,os,pathlib,sys,tarfile
manifest=json.loads(sys.argv[1]); dest=pathlib.Path(sys.argv[2])
archive=dest/'code-payload-v1.tar.gz'; raw=archive.read_bytes()
assert len(raw)==manifest['archive']['bytes'] and hashlib.sha256(raw).hexdigest()==manifest['archive']['sha256']
files=manifest['files']; cached={}
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tar:
 members=tar.getmembers()
 assert len(members)==len(files)==8 and {m.name for m in members}==set(files)
 for member in members:
  assert member.isfile() and pathlib.Path(member.name).name==member.name and member.size==files[member.name]['bytes']
  stream=tar.extractfile(member); assert stream is not None
  value=stream.read(); assert hashlib.sha256(value).hexdigest()==files[member.name]['sha256']
  cached[member.name]=value
code=dest/'code-v1'; code.mkdir()
for name,value in cached.items():
 assert files[name]['path']==str(code/name)
 with (code/name).open('xb') as out: out.write(value); out.flush(); os.fsync(out.fileno())
print(json.dumps({'installed':len(cached),'archive':manifest['archive']}))
"""

REMOTE_RUN = r"""
import hashlib,json,os,pathlib,sys
code=pathlib.Path(sys.argv[1]); expected=json.loads(sys.argv[2]); cached={}
for name in ('inspect_endpoints_cpu.py','request-v1.json'):
 fd=os.open(code/name,os.O_RDONLY|os.O_NOFOLLOW)
 with os.fdopen(fd,'rb') as stream: value=stream.read()
 assert len(value)==expected[name]['bytes'] and hashlib.sha256(value).hexdigest()==expected[name]['sha256']
 cached[name]=value
sys.argv=[str(code/'inspect_endpoints_cpu.py'),cached['request-v1.json'].decode()]
exec(compile(cached['inspect_endpoints_cpu.py'],sys.argv[0],'exec'),{'__name__':'__main__','__file__':sys.argv[0]})
"""


def remote(
    script: str, arguments: list[str], timeout: int
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*SSH, HOST, shlex.join([PYTHON, "-u", "-c", script, *arguments])],
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def write_new(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def dispatch(prepared: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    # All package bytes derive from same-FD snapshots; replacement is rejected before ANY transport.
    unchanged(prepared["snapshots"])
    write_new(
        root / "inspection-dispatch-v1.json",
        encoded(
            {
                "schema": "endpoint-inspection-dispatch/v1",
                "archive": prepared["archive_binding"],
                "files": prepared["files"],
                "retry_allowed": False,
                **FLAGS,
            }
        ),
    )
    write_new(root / "inspection-request-v1.json", encoded(prepared["request"]))
    archive = root / "inspection-code-payload-v1.tar.gz"
    write_new(archive, prepared["archive"])
    manifest = {"archive": prepared["archive_binding"], "files": prepared["files"]}
    stages = [
        (
            "admission",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).mkdir(exist_ok=False)",
            [DEST],
            30,
        ),
        ("install", REMOTE_INSTALL, [json.dumps(manifest), DEST], 60),
        (
            "inspection",
            REMOTE_RUN,
            [DEST + "/code-v1", json.dumps(prepared["files"])],
            660,
        ),
    ]
    for stage, script, arguments, timeout in stages:
        if stage == "install":
            copy = subprocess.run(
                [
                    "scp",
                    *SSH[1:],
                    str(archive),
                    HOST + ":" + DEST + "/code-payload-v1.tar.gz",
                ],
                capture_output=True,
                timeout=90,
                check=False,
            )
            write_new(root / "inspection-upload-stdout-v1.bin", copy.stdout)
            write_new(root / "inspection-upload-stderr-v1.bin", copy.stderr)
            write_new(
                root / "inspection-upload-v1.json",
                encoded(
                    {
                        "returncode": copy.returncode,
                        "stdout": copy.stdout.decode(errors="replace"),
                        "stderr": copy.stderr.decode(errors="replace"),
                    }
                ),
            )
            require(copy.returncode == 0, "metadata upload failed; no automatic retry")
        try:
            result = remote(script, arguments, timeout)
        except subprocess.TimeoutExpired as error:
            stdout = error.stdout or b""
            stderr = error.stderr or b""
            if isinstance(stdout, str):
                stdout = stdout.encode()
            if isinstance(stderr, str):
                stderr = stderr.encode()
            write_new(root / ("inspection-" + stage + "-stdout-v1.bin"), stdout)
            write_new(root / ("inspection-" + stage + "-stderr-v1.bin"), stderr)
            write_new(
                root / ("inspection-" + stage + "-timeout-v1.json"),
                encoded(
                    {
                        "stdout": stdout.decode(errors="replace"),
                        "stderr": stderr.decode(errors="replace"),
                        "retry_allowed": False,
                    }
                ),
            )
            raise
        # Persist original stdout/stderr before any parse, including all failures.
        write_new(root / ("inspection-" + stage + "-stdout-v1.bin"), result.stdout)
        write_new(root / ("inspection-" + stage + "-stderr-v1.bin"), result.stderr)
        write_new(
            root / ("inspection-" + stage + "-exit-v1.json"),
            encoded({"returncode": result.returncode, "retry_allowed": False}),
        )
        require(
            result.returncode == 0,
            stage + " failed; inspect evidence, never retry hashes",
        )
        if stage == "inspection":
            write_new(root / "inspection-response-v1.json", result.stdout)
            value = json.loads(result.stdout)
            require(
                value.get("inspection_passed") is True
                and value.get("new_endpoint_collector_hashes") == 2
                and value.get("historical_tensor_hashes") == 0,
                "inspection result invalid",
            )
            return value
    raise AssertionError("missing inspection")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    prepared = prepare()
    if args.execute:
        value = dispatch(prepared)
        print(
            json.dumps(
                {
                    "inspection_passed": value["inspection_passed"],
                    "new_endpoint_collector_hashes": value[
                        "new_endpoint_collector_hashes"
                    ],
                    **FLAGS,
                }
            )
        )
    else:
        unchanged(prepared["snapshots"])
        print(
            json.dumps(
                {
                    "cpu_preparation_passed": True,
                    "staged_metadata_files": len(prepared["files"]),
                    "archive_bytes": len(prepared["archive"]),
                    "transport_calls": 0,
                    **FLAGS,
                }
            )
        )


if __name__ == "__main__":
    main()
