from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from typing import Any

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.publication import r2_publisher
from campaigns.qwen38_flagship_hillclimb_20261122.publication.tool import MANIFEST_NAME, PublicationError


class FakeR2:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.puts: list[dict[str, Any]] = []
        self.corrupt_get = False

    def list_objects_v2(self, *, Bucket: str, Prefix: str, MaxKeys: int) -> dict[str, Any]:
        keys = [key for bucket, key in self.objects if bucket == Bucket and key.startswith(Prefix)][:MaxKeys]
        return {"KeyCount": len(keys), "Contents": [{"Key": key} for key in keys]}

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        key = (kwargs["Bucket"], kwargs["Key"])
        if kwargs.get("IfNoneMatch") != "*":
            raise AssertionError("uploads must be conditional")
        if key in self.objects:
            raise RuntimeError("precondition failed")
        body = bytes(kwargs["Body"])
        self.objects[key] = {
            "Body": body,
            "Metadata": dict(kwargs["Metadata"]),
            "ChecksumSHA256": kwargs["ChecksumSHA256"],
            "ContentType": kwargs["ContentType"],
        }
        self.puts.append(dict(kwargs))
        return {}

    def head_object(self, *, Bucket: str, Key: str, ChecksumMode: str) -> dict[str, Any]:
        assert ChecksumMode == "ENABLED"
        item = self.objects[(Bucket, Key)]
        return {
            "ContentLength": len(item["Body"]),
            "Metadata": item["Metadata"],
            "ChecksumSHA256": item["ChecksumSHA256"],
        }

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        body = self.objects[(Bucket, Key)]["Body"]
        return {"Body": io.BytesIO(b"corrupt" if self.corrupt_get else body)}


def config() -> r2_publisher.R2Config:
    return r2_publisher.R2Config(
        endpoint_url="https://account.r2.cloudflarestorage.com",
        access_key_id="not-a-real-key",
        secret_access_key="not-a-real-secret",
        bucket="release-bucket",
        base_prefix="flagship/releases",
    )


def artifacts(tmp_path: Path) -> Path:
    root = tmp_path / "release"
    (root / "nested").mkdir(parents=True, exist_ok=True)
    (root / "model.bin").write_bytes(b"model bytes")
    (root / "nested" / "results.json").write_text('{"ok": true}\n')
    return root


def test_config_requires_all_remote_values_from_environment() -> None:
    with pytest.raises(PublicationError, match="R2_SECRET_ACCESS_KEY"):
        r2_publisher.R2Config.from_environment({
            "R2_ENDPOINT_URL": "https://example.r2.cloudflarestorage.com",
            "R2_ACCESS_KEY_ID": "key",
            "R2_BUCKET": "bucket",
            "R2_BASE_PREFIX": "releases/final",
        })
    loaded = r2_publisher.R2Config.from_environment({
        "R2_ENDPOINT_URL": "https://example.r2.cloudflarestorage.com",
        "R2_ACCESS_KEY_ID": "key",
        "R2_SECRET_ACCESS_KEY": "secret",
        "R2_BUCKET": "bucket",
        "R2_BASE_PREFIX": "releases/final",
    })
    assert loaded.access_key_id == "key"
    assert loaded.secret_access_key == "secret"


@pytest.mark.parametrize("name,value", [
    ("R2_ENDPOINT_URL", "http://insecure.example"),
    ("R2_BUCKET", "bad/bucket"),
    ("R2_BASE_PREFIX", "../escape"),
])
def test_config_rejects_unsafe_remote_configuration(name: str, value: str) -> None:
    environment = {
        "R2_ENDPOINT_URL": "https://example.r2.cloudflarestorage.com",
        "R2_ACCESS_KEY_ID": "key",
        "R2_SECRET_ACCESS_KEY": "secret",
        "R2_BUCKET": "bucket",
        "R2_BASE_PREFIX": "releases/final",
    }
    environment[name] = value
    with pytest.raises(PublicationError):
        r2_publisher.R2Config.from_environment(environment)


def test_publish_uses_unique_prefix_conditional_uploads_and_verifies_every_object(tmp_path: Path) -> None:
    fake = FakeR2()
    prefix = r2_publisher.publish_release(
        artifacts(tmp_path), "qwen38-final", config=config(), client=fake, nonce="0123456789abcdef",
    )

    assert prefix.startswith("flagship/releases/qwen38-final-")
    assert prefix.endswith("-0123456789abcdef")
    assert len(fake.puts) == 3
    assert fake.puts[-1]["Key"] == f"{prefix}/{MANIFEST_NAME}"
    assert all(upload["IfNoneMatch"] == "*" for upload in fake.puts)
    for upload in fake.puts:
        digest = hashlib.sha256(upload["Body"]).digest()
        assert upload["ChecksumAlgorithm"] == "SHA256"
        assert upload["ChecksumSHA256"] == base64.b64encode(digest).decode("ascii")
        assert upload["Metadata"] == {"sha256": digest.hex()}


def test_publish_refuses_nonempty_prefix_before_upload(tmp_path: Path) -> None:
    fake = FakeR2()
    expected_prefix = r2_publisher.publish_release(
        artifacts(tmp_path), "qwen38-final", config=config(), client=fake, nonce="same-nonce",
    )
    count = len(fake.puts)
    with pytest.raises(PublicationError, match="refusing to overwrite"):
        r2_publisher.publish_release(
            artifacts(tmp_path), "qwen38-final", config=config(), client=fake, nonce="same-nonce",
        )
    assert len(fake.puts) == count
    assert any(key.startswith(f"{expected_prefix}/") for _, key in fake.objects)


def test_publish_fails_closed_when_downloaded_content_does_not_match(tmp_path: Path) -> None:
    fake = FakeR2()
    fake.corrupt_get = True
    with pytest.raises(PublicationError, match="content verification failed"):
        r2_publisher.publish_release(
            artifacts(tmp_path), "qwen38-final", config=config(), client=fake, nonce="verification-test",
        )


def test_immutable_put_failure_does_not_expose_secret(tmp_path: Path) -> None:
    class RejectingR2(FakeR2):
        def put_object(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("provider error containing not-a-real-secret")

    with pytest.raises(PublicationError) as caught:
        r2_publisher.publish_release(
            artifacts(tmp_path), "qwen38-final", config=config(), client=RejectingR2(), nonce="rejected-upload",
        )
    assert "not-a-real-secret" not in str(caught.value)
    assert "no object was overwritten" in str(caught.value)
