"""Fail-closed per-file staging for the CUDA mechanism diagnostic inputs."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from typing import Any, Mapping, Sequence


SCHEMA = "cross-family-mechanism-cuda-staging-upload/v1"
RECEIPT_SCHEMA = "cross-family-mechanism-cuda-input-staging/v1"
KINDS = {"capture_shard": 24, "mapper_checkpoint": 1, "qwen_artifact": 10}
AUTHORIZED_HOSTS = {"192.222.52.111", "192.222.58.253"}
BLOCK_BYTES = 8 << 20
SHA256 = re.compile(r"[0-9a-f]{64}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": file_sha256(path), "bytes": path.stat().st_size}


def _exists(path: Path) -> bool:
    return os.path.lexists(path)


def _relative(value: Any) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("remote relative path must be a nonempty POSIX string")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe remote relative path: {value!r}")
    if str(path) != value:
        raise ValueError(f"noncanonical remote relative path: {value!r}")
    return path


def validate_manifest(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("staging manifest schema changed")
    root_value = value.get("remote_destination_root")
    if not isinstance(root_value, str):
        raise ValueError("remote destination root missing")
    root = PurePosixPath(root_value)
    if not root.is_absolute() or ".." in root.parts or str(root) != root_value:
        raise ValueError("remote destination root is unsafe or noncanonical")
    hosts = value.get("authorized_hosts")
    if (not isinstance(hosts, list)
            or {row.get("host") for row in hosts if isinstance(row, dict)} != AUTHORIZED_HOSTS
            or len(hosts) != len(AUTHORIZED_HOSTS)):
        raise ValueError("authorized host closure changed")
    rows = value.get("files")
    if not isinstance(rows, list) or len(rows) != sum(KINDS.values()):
        raise ValueError("staging manifest must contain exactly 35 files")
    seen_relative: set[str] = set()
    seen_remote: set[str] = set()
    counts = {kind: 0 for kind in KINDS}
    total = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") not in KINDS:
            raise ValueError("invalid staging file record")
        relative = _relative(row.get("remote_relative_path"))
        expected_remote = str(root / relative)
        if row.get("remote_path") != expected_remote:
            raise ValueError("remote path does not match destination root and relative path")
        if str(relative) in seen_relative or expected_remote in seen_remote:
            raise ValueError("duplicate staging destination")
        seen_relative.add(str(relative))
        seen_remote.add(expected_remote)
        local = row.get("local_path")
        sha = row.get("sha256")
        size = row.get("bytes")
        if (not isinstance(local, str) or not Path(local).is_absolute()
                or not isinstance(sha, str) or SHA256.fullmatch(sha) is None
                or isinstance(size, bool) or not isinstance(size, int) or size <= 0
                or not isinstance(row.get("local_symlink_allowed"), bool)):
            raise ValueError("invalid local binding")
        counts[row["kind"]] += 1
        total += size
    if counts != KINDS or value.get("kind_counts") != KINDS:
        raise ValueError("staging kind closure changed")
    if value.get("total_bytes") != total:
        raise ValueError("staging byte total changed")
    return value


def load_manifest(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("manifest must be a regular non-symlink file")
    return validate_manifest(json.loads(path.read_text()))


def _verify_file(
    path: Path, row: Mapping[str, Any], *, allow_symlink: bool,
    enforce_local_resolution: bool = False,
) -> None:
    if not _exists(path):
        raise FileNotFoundError(path)
    if path.is_symlink() and not allow_symlink:
        raise ValueError(f"symlink input rejected: {path}")
    resolved = path.resolve(strict=True)
    mode = resolved.stat().st_mode
    if not stat.S_ISREG(mode):
        raise ValueError(f"input is not a regular file: {path}")
    if resolved.stat().st_size != row["bytes"] or file_sha256(resolved) != row["sha256"]:
        raise ValueError(f"input binding mismatch: {path}")
    expected_resolved = row.get("local_resolved_path")
    if enforce_local_resolution and expected_resolved is not None and str(resolved) != expected_resolved:
        raise ValueError(f"local symlink resolution changed: {path}")


def verify_local_sources(manifest: Mapping[str, Any]) -> dict[str, Any]:
    checked = validate_manifest(dict(manifest))
    for row in checked["files"]:
        _verify_file(Path(row["local_path"]), row, allow_symlink=row["local_symlink_allowed"],
                     enforce_local_resolution=True)
    return {"files": len(checked["files"]), "bytes": checked["total_bytes"], "verified": True}


def _inventory(root: Path) -> dict[str, Path]:
    if root.is_symlink() or not root.is_dir() or root.resolve() != root:
        raise ValueError(f"staging root must be a real directory: {root}")
    found: dict[str, Path] = {}
    for directory, names, filenames in os.walk(root, followlinks=False):
        parent = Path(directory)
        for name in names:
            child = parent / name
            if child.is_symlink():
                raise ValueError(f"symlink directory rejected: {child}")
        for name in filenames:
            child = parent / name
            if child.is_symlink() or not child.is_file():
                raise ValueError(f"non-regular staged input rejected: {child}")
            relative = child.relative_to(root).as_posix()
            _relative(relative)
            found[relative] = child
    return found


def verify_tree(manifest: Mapping[str, Any], root: Path) -> dict[str, Any]:
    checked = validate_manifest(dict(manifest))
    expected = {row["remote_relative_path"]: row for row in checked["files"]}
    actual = _inventory(root)
    if set(actual) != set(expected):
        raise ValueError("staged file closure differs from manifest")
    for relative, row in expected.items():
        _verify_file(actual[relative], row, allow_symlink=False)
    return {"files": len(expected), "bytes": checked["total_bytes"], "verified": True}


def _safe_parent(path: Path) -> None:
    if path.is_symlink() or not path.is_dir() or path.resolve() != path:
        raise ValueError(f"destination parent must be a real directory: {path}")


def stage_inputs(manifest: Mapping[str, Any], incoming_root: Path, destination_root: Path) -> dict[str, Any]:
    checked = validate_manifest(dict(manifest))
    if str(destination_root) != checked["remote_destination_root"]:
        raise ValueError("destination root differs from manifest")
    if _exists(destination_root):
        raise FileExistsError(f"refusing to overwrite destination: {destination_root}")
    _safe_parent(destination_root.parent)
    verify_tree(checked, incoming_root)  # Validate every input before the first output write.
    destination_root.mkdir()
    try:
        for row in checked["files"]:
            relative = Path(*_relative(row["remote_relative_path"]).parts)
            source = incoming_root / relative
            destination = destination_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.parent.is_symlink() or not destination.parent.resolve().is_relative_to(destination_root):
                raise ValueError("unsafe destination parent")
            with source.open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=BLOCK_BYTES)
                dst.flush()
                os.fsync(dst.fileno())
        result = verify_tree(checked, destination_root)
    except BaseException:
        # Partial output is durable evidence. Recovery uses a new destination version.
        raise
    return result


def write_receipt(
    path: Path, *, manifest_path: Path, manifest: Mapping[str, Any], host: str,
    destination_root: Path, result: Mapping[str, Any],
) -> dict[str, Any]:
    validate_manifest(dict(manifest))
    if host not in AUTHORIZED_HOSTS:
        raise ValueError("receipt host is not authorized")
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest": binding(manifest_path),
        "staging_script": binding(Path(__file__)),
        "destination_root": str(destination_root),
        "host": host,
        "verified_files": result["files"],
        "verified_bytes": result["bytes"],
        "exact_staged_closure": True,
        "all_file_hashes_and_sizes_verified": True,
        "exclusive_destination": True,
        "gpu_started": False,
        "model_loaded": False,
        "quality_certified": False,
    }
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("verify-local", "verify-staged", "stage"), required=True)
    parser.add_argument("--incoming-root", type=Path)
    parser.add_argument("--destination-root", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--host")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    if args.mode == "verify-local":
        result = verify_local_sources(manifest)
    elif args.mode == "verify-staged":
        if args.destination_root is None:
            parser.error("--destination-root is required")
        if str(args.destination_root) != manifest["remote_destination_root"]:
            raise ValueError("destination root differs from manifest")
        result = verify_tree(manifest, args.destination_root)
    else:
        if (args.incoming_root is None or args.destination_root is None or args.receipt is None
                or args.host is None):
            parser.error("stage requires --incoming-root, --destination-root, --receipt, and --host")
        if _exists(args.receipt):
            raise FileExistsError(f"refusing to overwrite receipt: {args.receipt}")
        result = stage_inputs(manifest, args.incoming_root, args.destination_root)
        write_receipt(args.receipt, manifest_path=args.manifest, manifest=manifest, host=args.host,
                      destination_root=args.destination_root, result=result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
