#!/usr/bin/env python3
"""Fail-closed, no-launch staging for the post-native mapped handoff.

The tool verifies frozen local H200 evidence, snapshots exactly one Lambda base and
shard with matching remote checksums before and after SCP, seeds a new partial
mapped root, and assembles a separate acceleration root using physical copies.
It then transfers the preserved native root to a new remote canonical path and
regenerates its checksum record there. It never starts recovery or stops Lambda.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122.finalize_local_release import (
    OrchestrationError as PreservationError,
)
from campaigns.qwen38_flagship_hillclimb_20261122.finalize_local_release import (
    verify_preservation,
)
from campaigns.qwen38_flagship_hillclimb_20261122.seed_partial_mapped_results import (
    seed_partial,
)

FORMAT = "qwen38-post-native-handoff-v1"
Run = Callable[..., subprocess.CompletedProcess[str]]


class StagingError(RuntimeError):
    """A staging invariant was not satisfied."""


def _run(argv: Sequence[str], *, run: Run) -> str:
    result = run(list(argv), text=True, capture_output=True, check=False)
    if result.returncode:
        raise StagingError(f"command failed ({result.returncode}): {shlex.join(argv)}\n{result.stderr.strip()}")
    return result.stdout


def _remote(host: str, command: str, *, run: Run) -> str:
    return _run(["ssh", "--", host, command], run=run)


def _remote_sha256(host: str, path: str, *, run: Run) -> str:
    output = _remote(host, f"sha256sum -- {shlex.quote(path)}", run=run).strip().split()
    if len(output) < 2 or len(output[0]) != 64 or any(c not in "0123456789abcdef" for c in output[0]):
        raise StagingError(f"invalid remote sha256sum output for {path}")
    return output[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(root: Path) -> list[dict[str, Any]]:
    if root.is_symlink() or not root.is_dir():
        raise StagingError(f"root must be a real directory: {root}")
    entries: list[dict[str, Any]] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        parent = Path(directory)
        for name in (*dirnames, *filenames):
            path = parent / name
            info = path.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise StagingError(f"refusing symlink: {path}")
            if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                raise StagingError(f"refusing special path: {path}")
        for name in filenames:
            path = parent / name
            entries.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return sorted(entries, key=lambda item: item["path"])


def _require_new(*paths: Path) -> None:
    for path in paths:
        if path.exists() or path.is_symlink():
            raise StagingError(f"output must not exist: {path}")
        if path.parent.is_symlink() or not path.parent.is_dir():
            raise StagingError(f"output parent must be a real directory: {path.parent}")


def _copy_tree(source: Path, destination: Path) -> None:
    _inventory(source)
    shutil.copytree(source, destination, symlinks=False, copy_function=shutil.copy2)
    if _inventory(destination) != _inventory(source):
        raise StagingError(f"copied tree checksum mismatch: {source}")


def _snapshot_lambda(host: str, base: str, shard: str, destination: Path, *, run: Run) -> dict[str, Any]:
    before = {path: _remote_sha256(host, path, run=run) for path in (base, shard)}
    destination.mkdir()
    def local_path(remote_path: str) -> Path:
        parts = PurePosixPath(remote_path).parts
        try:
            index = parts.index("results")
        except ValueError as exc:
            raise StagingError(f"remote RowLog path lacks results component: {remote_path}") from exc
        return destination.joinpath(*parts[index:])
    local_base = local_path(base)
    local_shard = local_path(shard)
    if local_base == local_shard:
        raise StagingError("remote base and shard paths must differ")
    local_base.parent.mkdir(parents=True, exist_ok=True)
    for remote_path, local_path in ((base, local_base), (shard, local_shard)):
        _run(["scp", "--", f"{host}:{remote_path}", str(local_path)], run=run)
    after = {path: _remote_sha256(host, path, run=run) for path in (base, shard)}
    if before != after:
        raise StagingError("Lambda RowLog changed during read-only snapshot")
    for remote_path, local_path in ((base, local_base), (shard, local_shard)):
        if _sha256(local_path) != before[remote_path]:
            raise StagingError(f"SCP checksum mismatch: {remote_path}")
    return {"before": before, "after": after, "base": str(local_base), "shard": str(local_shard)}


def _transfer_native(
    host: str, source: Path, remote_root: str, remote_record: str, checksum_tool: Path, *, run: Run
) -> Mapping[str, Any]:
    parent = str(PurePosixPath(remote_root).parent)
    name = PurePosixPath(remote_root).name
    staging = f"{parent}/.{name}.staging"
    tool_remote = f"{parent}/.{name}.write-checksums.py"
    q = shlex.quote
    _remote(host, f"test ! -e {q(remote_root)} && test ! -e {q(remote_record)} && test ! -e {q(staging)} && mkdir -p -- {q(staging)}", run=run)
    _run(["scp", "-r", "--", f"{source}/.", f"{host}:{staging}/"], run=run)
    _run(["scp", "--", str(checksum_tool), f"{host}:{tool_remote}"], run=run)
    _remote(host, f"mv -- {q(staging)} {q(remote_root)} && python3 {q(tool_remote)} {q(remote_root)} {q(remote_record)} && rm -- {q(tool_remote)}", run=run)
    with tempfile.TemporaryDirectory(prefix="qwen38-remote-record-") as temporary:
        local_record = Path(temporary) / "record.json"
        _run(["scp", "--", f"{host}:{remote_record}", str(local_record)], run=run)
        try:
            record = json.loads(local_record.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StagingError(f"invalid remote checksum record: {exc}") from exc
    expected = _inventory(source)
    if record.get("format") != "qwen38-preserved-root-checksums-v1" or record.get("root") != remote_root or record.get("files") != expected:
        raise StagingError("remote native checksum record does not match local preserved root")
    payload = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    if record.get("inventory_sha256") != hashlib.sha256(payload).hexdigest():
        raise StagingError("remote native inventory checksum is invalid")
    return record


def stage(args: argparse.Namespace, *, run: Run = subprocess.run) -> dict[str, Any]:
    _require_new(args.lambda_snapshot_root, args.partial_mapped_root, args.acceleration_root, args.report)
    try:
        native_verified = verify_preservation(args.native_root, args.native_record, "H200 native")
        h200_verified = verify_preservation(args.h200_evidence_root, args.h200_evidence_record, "H200 mapped evidence")
    except PreservationError as exc:
        raise StagingError(str(exc)) from exc

    immutable = {
        "native": _inventory(args.native_root),
        "h200_evidence": _inventory(args.h200_evidence_root),
        "data": _inventory(args.data_root),
        "tokcache": _inventory(args.tokcache_root),
    }
    snapshot = _snapshot_lambda(args.lambda_host, args.lambda_base, args.lambda_shard, args.lambda_snapshot_root, run=run)
    seed_manifest = seed_partial(args.lambda_snapshot_root, args.h200_evidence_root, args.partial_mapped_root)

    args.acceleration_root.mkdir()
    _copy_tree(args.data_root, args.acceleration_root / "data")
    _copy_tree(args.tokcache_root, args.acceleration_root / "tokcache")
    _copy_tree(args.partial_mapped_root / "results", args.acceleration_root / "results")
    shutil.copy2(args.partial_mapped_root / "partial-mapped-seed-manifest.json", args.acceleration_root)
    acceleration_inventory = _inventory(args.acceleration_root)

    checksum_tool = Path(__file__).with_name("write_preserved_root_checksums.py").resolve()
    remote_record = _transfer_native(
        args.lambda_host, args.native_root, args.remote_native_root, args.remote_native_record,
        checksum_tool, run=run,
    )
    current = {
        "native": _inventory(args.native_root),
        "h200_evidence": _inventory(args.h200_evidence_root),
        "data": _inventory(args.data_root),
        "tokcache": _inventory(args.tokcache_root),
    }
    if current != immutable:
        raise StagingError("a source tree changed during staging")

    report = {
        "format": FORMAT,
        "no_launch": True,
        "lambda_stop_attempted": False,
        "lambda_snapshot": snapshot,
        "native_preservation": native_verified,
        "h200_evidence_preservation": h200_verified,
        "partial_mapped_manifest": seed_manifest,
        "acceleration_root": str(args.acceleration_root.resolve()),
        "acceleration_inventory": acceleration_inventory,
        "remote_native_root": args.remote_native_root,
        "remote_native_record": args.remote_native_record,
        "remote_native_inventory_sha256": remote_record["inventory_sha256"],
        "source_immutability_verified": True,
        "handoff_ready": True,
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-host", required=True)
    parser.add_argument("--lambda-base", required=True)
    parser.add_argument("--lambda-shard", required=True)
    parser.add_argument("--lambda-snapshot-root", type=Path, required=True)
    parser.add_argument("--h200-evidence-root", type=Path, required=True)
    parser.add_argument("--h200-evidence-record", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--native-record", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--tokcache-root", type=Path, required=True)
    parser.add_argument("--partial-mapped-root", type=Path, required=True)
    parser.add_argument("--acceleration-root", type=Path, required=True)
    parser.add_argument("--remote-native-root", required=True)
    parser.add_argument("--remote-native-record", required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        stage(parse_args(argv))
    except (StagingError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
