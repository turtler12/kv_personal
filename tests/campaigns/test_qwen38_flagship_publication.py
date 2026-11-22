from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.publication import tool


def artifacts(tmp_path: Path) -> Path:
    root = tmp_path / "artifacts"
    (root / "scores").mkdir(parents=True)
    (root / "summary.txt").write_text("final\n")
    (root / "scores" / "results.json").write_text('{"score": 1}\n')
    return root


def test_manifest_is_deterministic_and_rejects_symlinks(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    first = tool.build_manifest(root)
    second = tool.build_manifest(root)
    assert first == second
    assert [item["path"] for item in first["files"]] == ["scores/results.json", "summary.txt"]
    (root / "link").symlink_to(root / "summary.txt")
    with pytest.raises(tool.PublicationError, match="Symbolic|symbolic"):
        tool.build_manifest(root)


def test_publish_is_immutable_resumable_and_uploads_manifest_last(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    calls: list[list[str]] = []
    uploaded: list[bytes] = []

    def runner(command: list[str], **_: object) -> SimpleNamespace:
        calls.append(command)
        uploaded.append(Path(command[2]).read_bytes())
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    manifest = tool.publish(root, "r2:bucket/public/run-1", runner=runner)
    assert len(calls) == 3
    assert all("--immutable" in command for command in calls)
    assert all(command[:2] == ["rclone", "copyto"] for command in calls)
    assert calls[-1][3] == "r2:bucket/public/run-1/publication-manifest.json"
    assert json.loads(uploaded[-1]) == manifest
    assert not any(part in {"delete", "purge", "sync"} for command in calls for part in command)


def test_upload_failure_redacts_environment_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = artifacts(tmp_path)
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "do-not-print-this")

    def runner(*_: object, **__: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout="", stderr="failure do-not-print-this")

    with pytest.raises(tool.PublicationError) as caught:
        tool.publish(root, "r2:bucket/public/run-1", runner=runner)
    assert "do-not-print-this" not in str(caught.value)
    assert "[REDACTED]" in str(caught.value)


class Response(io.BytesIO):
    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def test_public_verification_uses_only_http_and_checks_hashes(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    manifest = tool.build_manifest(root)
    objects = {item["path"]: (root / item["path"]).read_bytes() for item in manifest["files"]}
    objects[tool.MANIFEST_NAME] = tool.manifest_bytes(manifest)
    requested: list[str] = []

    def opener(request: object, timeout: int) -> Response:
        assert timeout == 30
        url = request.full_url  # type: ignore[attr-defined]
        requested.append(url)
        return Response(objects[url.rsplit("/", 1)[-1]] if "scores/" not in url else objects["scores/results.json"])

    assert tool.verify("https://public.example/campaign/run-1", opener=opener) == manifest
    assert requested[0].endswith("/publication-manifest.json")
    assert all(url.startswith("https://public.example/") for url in requested)


def test_public_verification_rejects_corruption_and_bad_urls(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    manifest = tool.build_manifest(root)
    manifest_raw = tool.manifest_bytes(manifest)

    def opener(request: object, timeout: int) -> Response:
        url = request.full_url  # type: ignore[attr-defined]
        return Response(manifest_raw if url.endswith(tool.MANIFEST_NAME) else b"corrupt")

    with pytest.raises(tool.PublicationError, match="mismatch"):
        tool.verify("https://public.example/run", opener=opener)
    with pytest.raises(tool.PublicationError, match="http"):
        tool.verify("file:///tmp/run", opener=opener)
    with pytest.raises(tool.PublicationError, match="credentials"):
        tool.verify("https://user:secret@public.example/run", opener=opener)


def test_public_fetch_wraps_network_errors() -> None:
    def opener(*_: object, **__: object) -> Response:
        raise URLError("offline")

    with pytest.raises(tool.PublicationError, match="public fetch failed"):
        tool.verify("https://public.example/run", opener=opener)
