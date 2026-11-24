#!/usr/bin/env python3
"""Upload a release to a new immutable R2 prefix and verify every object."""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from campaigns.qwen38_flagship_hillclimb_20261122.publication.tool import (
    MANIFEST_NAME,
    PublicationError,
    build_manifest,
    manifest_bytes,
)

ENV_ENDPOINT = "R2_ENDPOINT_URL"
ENV_ACCESS_KEY = "R2_ACCESS_KEY_ID"
ENV_SECRET_KEY = "R2_SECRET_ACCESS_KEY"
ENV_BUCKET = "R2_BUCKET"
ENV_BASE_PREFIX = "R2_BASE_PREFIX"
RELEASE_ID_RE = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?\Z")


class R2Client(Protocol):
    def list_objects_v2(self, **kwargs: Any) -> Mapping[str, Any]: ...

    def put_object(self, **kwargs: Any) -> Mapping[str, Any]: ...

    def head_object(self, **kwargs: Any) -> Mapping[str, Any]: ...

    def get_object(self, **kwargs: Any) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class R2Config:
    endpoint_url: str
    access_key_id: str
    secret_access_key: str
    bucket: str
    base_prefix: str

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None) -> R2Config:
        env = os.environ if environment is None else environment
        missing = [name for name in (ENV_ENDPOINT, ENV_ACCESS_KEY, ENV_SECRET_KEY, ENV_BUCKET, ENV_BASE_PREFIX) if not env.get(name)]
        if missing:
            raise PublicationError(f"missing required environment variables: {', '.join(missing)}")
        endpoint = env[ENV_ENDPOINT]
        if not endpoint.startswith("https://") or "@" in endpoint:
            raise PublicationError(f"{ENV_ENDPOINT} must be an HTTPS URL without embedded credentials")
        bucket = _safe_component(env[ENV_BUCKET], ENV_BUCKET)
        base_prefix = _safe_prefix(env[ENV_BASE_PREFIX], ENV_BASE_PREFIX)
        return cls(endpoint, env[ENV_ACCESS_KEY], env[ENV_SECRET_KEY], bucket, base_prefix)


def _safe_component(value: str, name: str) -> str:
    if not RELEASE_ID_RE.fullmatch(value):
        raise PublicationError(f"{name} contains unsafe characters")
    return value


def _safe_prefix(value: str, name: str) -> str:
    if value.startswith("/") or value.endswith("/"):
        raise PublicationError(f"{name} must not start or end with a slash")
    path = PurePosixPath(value)
    if not value or any(part in {"", ".", ".."} for part in path.parts):
        raise PublicationError(f"{name} is not a safe object prefix")
    for part in path.parts:
        _safe_component(part, name)
    return path.as_posix()


def create_client(config: R2Config) -> R2Client:
    """Create an S3-compatible client without logging or returning credentials."""
    try:
        import boto3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise PublicationError("boto3 is required to publish to R2") from exc
    return boto3.client(
        "s3",
        endpoint_url=config.endpoint_url,
        aws_access_key_id=config.access_key_id,
        aws_secret_access_key=config.secret_access_key,
        region_name="auto",
    )


def _checksum(data: bytes) -> tuple[str, str]:
    raw = hashlib.sha256(data).digest()
    return raw.hex(), base64.b64encode(raw).decode("ascii")


def _object_key(prefix: str, relative: str) -> str:
    return f"{prefix}/{relative}"


def _assert_empty_prefix(client: R2Client, bucket: str, prefix: str) -> None:
    try:
        result = client.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/", MaxKeys=1)
    except Exception as exc:
        raise PublicationError("release prefix preflight failed") from exc
    if result.get("KeyCount") or result.get("Contents"):
        raise PublicationError("generated release prefix is not empty; refusing to overwrite")


def _read_body(body: Any) -> bytes:
    try:
        return body.read()
    finally:
        close = getattr(body, "close", None)
        if close is not None:
            close()


def _verify_uploaded(client: R2Client, bucket: str, key: str, data: bytes, sha256: str, encoded: str) -> None:
    try:
        head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except Exception as exc:
        raise PublicationError(f"uploaded metadata verification failed for {key}") from exc
    if head.get("ContentLength") != len(data):
        raise PublicationError(f"uploaded size verification failed for {key}")
    if head.get("Metadata", {}).get("sha256") != sha256:
        raise PublicationError(f"uploaded metadata checksum verification failed for {key}")
    if head.get("ChecksumSHA256") != encoded:
        raise PublicationError(f"uploaded object checksum verification failed for {key}")
    try:
        downloaded = _read_body(client.get_object(Bucket=bucket, Key=key)["Body"])
    except Exception as exc:
        raise PublicationError(f"uploaded content verification failed for {key}") from exc
    if len(downloaded) != len(data) or hashlib.sha256(downloaded).hexdigest() != sha256:
        raise PublicationError(f"uploaded content verification failed for {key}")


def _put_verified(client: R2Client, bucket: str, key: str, data: bytes, content_type: str) -> None:
    sha256, encoded = _checksum(data)
    try:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=data,
            ContentLength=len(data),
            ContentType=content_type,
            ChecksumAlgorithm="SHA256",
            ChecksumSHA256=encoded,
            Metadata={"sha256": sha256},
            IfNoneMatch="*",
        )
    except Exception as exc:
        raise PublicationError(f"immutable upload failed for {key}; no object was overwritten") from exc
    _verify_uploaded(client, bucket, key, data, sha256, encoded)


def publish_release(
    source: Path,
    release_id: str,
    *,
    config: R2Config | None = None,
    client: R2Client | None = None,
    nonce: str | None = None,
) -> str:
    """Publish and verify a release, returning its newly allocated immutable prefix."""
    release_id = _safe_component(release_id, "release ID")
    config = R2Config.from_environment() if config is None else config
    manifest = build_manifest(source)
    manifest_raw = manifest_bytes(manifest)
    manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
    unique = _safe_component(nonce or uuid.uuid4().hex, "release nonce")
    prefix = f"{config.base_prefix}/{release_id}-{manifest_digest[:16]}-{unique}"
    client = create_client(config) if client is None else client
    _assert_empty_prefix(client, config.bucket, prefix)

    root = source.resolve()
    for item in manifest["files"]:
        data = (root / item["path"]).read_bytes()
        if len(data) != item["size"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise PublicationError(f"source changed while publishing: {item['path']}")
        _put_verified(client, config.bucket, _object_key(prefix, item["path"]), data, "application/octet-stream")
    _put_verified(client, config.bucket, _object_key(prefix, MANIFEST_NAME), manifest_raw, "application/json")
    return prefix


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("release_id", help="safe label included in the generated unique prefix")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        prefix = publish_release(args.source, args.release_id)
    except PublicationError as exc:
        print(f"R2 publication failed: {exc}", file=sys.stderr)
        return 1
    print(f"R2 publication verified at s3://{os.environ[ENV_BUCKET]}/{prefix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
