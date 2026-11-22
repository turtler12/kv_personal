#!/usr/bin/env python3
"""Publish immutable campaign artifacts to R2 and verify them over public HTTP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_NAME = "publication-manifest.json"
SCHEMA = "kvt-campaign-publication-v1"
CHUNK_SIZE = 1024 * 1024


class PublicationError(RuntimeError):
    """A safe, user-facing publication or verification failure."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not value or value.startswith("/") or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise PublicationError(f"unsafe object path: {value!r}")
    return path.as_posix()


def build_manifest(source: Path) -> dict[str, Any]:
    source = source.resolve()
    if not source.is_dir():
        raise PublicationError(f"artifact source is not a directory: {source}")
    files: list[dict[str, Any]] = []
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise PublicationError(f"symbolic links are not publishable: {path.relative_to(source)}")
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        if relative == MANIFEST_NAME:
            raise PublicationError(f"artifact source must not contain reserved file {MANIFEST_NAME}")
        files.append({"path": _safe_relative_path(relative), "sha256": _sha256(path), "size": path.stat().st_size})
    if not files:
        raise PublicationError("artifact source contains no files")
    return {"schema": SCHEMA, "files": files}


def manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def _join_remote(prefix: str, relative: str) -> str:
    remote, separator, remote_path = prefix.partition(":")
    if (
        not separator
        or not remote
        or not remote_path
        or prefix.endswith("/")
        or prefix.startswith("-")
        or "//" in remote_path
        or any(part in {".", ".."} for part in PurePosixPath(remote_path).parts)
    ):
        raise PublicationError("R2 destination must be a non-empty rclone prefix without a trailing slash")
    _safe_relative_path(relative)
    return f"{prefix}/{relative}"


def _redact(text: str, environment: Mapping[str, str]) -> str:
    secrets = []
    for name, value in environment.items():
        upper = name.upper()
        if value and any(marker in upper for marker in ("SECRET", "TOKEN", "PASSWORD", "ACCESS_KEY", "PRIVATE_KEY")):
            secrets.append(value)
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return text


def _upload_one(source: Path, destination: str, *, runner: Any = subprocess.run) -> None:
    command = [
        "rclone", "copyto", str(source), destination, "--immutable", "--retries", "8", "--low-level-retries", "20",
    ]
    try:
        result = runner(command, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise PublicationError("rclone is required for publication") from exc
    if result.returncode:
        detail = _redact((result.stderr or result.stdout or "rclone failed").strip(), os.environ)
        raise PublicationError(f"upload failed for {source.name}: {detail}")


def publish(source: Path, destination: str, *, runner: Any = subprocess.run) -> dict[str, Any]:
    """Upload payload objects immutably, then upload the deterministic manifest as the commit marker."""
    manifest = build_manifest(source)
    source = source.resolve()
    for item in manifest["files"]:
        _upload_one(source / item["path"], _join_remote(destination, item["path"]), runner=runner)
    with tempfile.TemporaryDirectory(prefix="kvt-publication-") as temporary:
        manifest_path = Path(temporary) / MANIFEST_NAME
        manifest_path.write_bytes(manifest_bytes(manifest))
        _upload_one(manifest_path, _join_remote(destination, MANIFEST_NAME), runner=runner)
    return manifest


def _public_url(base_url: str, relative: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise PublicationError("public base URL must be an http(s) prefix without credentials, query, or fragment")
    encoded = "/".join(urllib.parse.quote(part, safe="") for part in PurePosixPath(_safe_relative_path(relative)).parts)
    return f"{base_url.rstrip('/')}/{encoded}"


def _download(url: str, *, opener: Any = urllib.request.urlopen) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "kvt-publication-verifier/1"})
    try:
        with opener(request, timeout=30) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PublicationError(f"public fetch failed for {url}: {exc}") from exc


def _verify_object(url: str, item: Mapping[str, Any], *, opener: Any = urllib.request.urlopen) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "kvt-publication-verifier/1"})
    digest = hashlib.sha256()
    size = 0
    try:
        with opener(request, timeout=30) as response:
            for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                size += len(chunk)
                digest.update(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PublicationError(f"public fetch failed for {url}: {exc}") from exc
    if size != item["size"]:
        raise PublicationError(f"size mismatch for {item['path']}: expected {item['size']}, got {size}")
    if digest.hexdigest() != item["sha256"]:
        raise PublicationError(f"SHA-256 mismatch for {item['path']}")


def _validated_manifest(raw: bytes) -> dict[str, Any]:
    try:
        manifest = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PublicationError("public manifest is not valid JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA or not isinstance(manifest.get("files"), list):
        raise PublicationError(f"public manifest does not use schema {SCHEMA}")
    seen: set[str] = set()
    for item in manifest["files"]:
        if not isinstance(item, dict):
            raise PublicationError("public manifest has an invalid file entry")
        path = _safe_relative_path(item.get("path", ""))
        digest = item.get("sha256")
        size = item.get("size")
        if path in seen or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise PublicationError(f"public manifest has invalid metadata for {path}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise PublicationError(f"public manifest has invalid size for {path}")
        seen.add(path)
    if not seen:
        raise PublicationError("public manifest contains no files")
    return manifest


def verify(base_url: str, *, opener: Any = urllib.request.urlopen) -> dict[str, Any]:
    """Verify the manifest and every artifact using unauthenticated HTTP GETs."""
    manifest = _validated_manifest(_download(_public_url(base_url, MANIFEST_NAME), opener=opener))
    for item in manifest["files"]:
        _verify_object(_public_url(base_url, item["path"]), item, opener=opener)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    publish_parser = subparsers.add_parser("publish", help="immutably upload an artifact directory with rclone")
    publish_parser.add_argument("source", type=Path)
    publish_parser.add_argument("destination", help="caller-provided rclone R2 prefix, for example r2:bucket/public/run")
    verify_parser = subparsers.add_parser("verify", help="verify a publication using public, unauthenticated HTTP")
    verify_parser.add_argument("public_base_url", help="public URL prefix containing publication-manifest.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = publish(args.source, args.destination) if args.command == "publish" else verify(args.public_base_url)
    except PublicationError as exc:
        print(f"publication tool: {exc}", file=sys.stderr)
        return 1
    total = sum(item["size"] for item in manifest["files"])
    print(f"{args.command} complete: {len(manifest['files'])} files, {total} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
