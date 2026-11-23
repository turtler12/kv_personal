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


def external_inventory(tmp_path: Path, files: list[dict[str, object]] | None = None) -> Path:
    path = tmp_path / "external.json"
    path.write_text(json.dumps({
        "schema": tool.EXTERNAL_SCHEMA,
        "source": "r2:bucket/preverified/maps",
        "files": files or [{"path": "maps/map-a.bin", "sha256": "a" * 64, "size": 72}],
    }))
    return path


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


def test_external_inventory_copies_server_side_and_manifest_is_last(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    inventory = external_inventory(tmp_path)
    calls: list[list[str]] = []
    manifest_payload = b""

    def runner(command: list[str], **_: object) -> SimpleNamespace:
        nonlocal manifest_payload
        calls.append(command)
        if command[1] == "lsf":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[1] == "size":
            return SimpleNamespace(returncode=0, stdout='{"count": 1, "bytes": 72}', stderr="")
        if command[1] == "copyto" and command[2].endswith(tool.MANIFEST_NAME):
            manifest_payload = Path(command[2]).read_bytes()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    manifest = tool.publish(root, "r2:bucket/public/new-run", external_inventory=inventory, runner=runner)

    assert calls[0] == ["rclone", "lsf", "r2:bucket/public/new-run", "--max-depth", "1"]
    external_copy = next(command for command in calls if command[1] == "copyto" and command[2].startswith("r2:"))
    assert external_copy[2:4] == [
        "r2:bucket/preverified/maps/maps/map-a.bin",
        "r2:bucket/public/new-run/maps/map-a.bin",
    ]
    assert "--immutable" in external_copy
    assert "--server-side-across-configs" in external_copy
    assert calls[-1][3].endswith(tool.MANIFEST_NAME)
    assert json.loads(manifest_payload) == manifest
    assert [item["path"] for item in manifest["files"]] == [
        "maps/map-a.bin", "scores/results.json", "summary.txt",
    ]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ([{"path": "../map.bin", "sha256": "a" * 64, "size": 1}], "unsafe"),
        ([{"path": "map.bin", "sha256": "A" * 64, "size": 1}], "SHA-256"),
        ([{"path": "map.bin", "sha256": "a" * 64, "size": True}], "size"),
        ([
            {"path": "map.bin", "sha256": "a" * 64, "size": 1},
            {"path": "map.bin", "sha256": "b" * 64, "size": 2},
        ], "duplicate"),
    ],
)
def test_external_inventory_rejects_invalid_metadata(
    tmp_path: Path, files: list[dict[str, object]], message: str,
) -> None:
    with pytest.raises(tool.PublicationError, match=message):
        tool.publish(
            artifacts(tmp_path),
            "r2:bucket/public/new-run",
            external_inventory=external_inventory(tmp_path, files),
            runner=lambda *_args, **_kwargs: pytest.fail("invalid inventory must not invoke rclone"),
        )


def test_external_publication_rejects_overlaps_existing_destination_and_size_mismatch(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    inventory = external_inventory(tmp_path)
    with pytest.raises(tool.PublicationError, match="prefixes must not overlap"):
        tool.publish(root, "r2:bucket/preverified/maps/new", external_inventory=inventory)

    def existing_runner(command: list[str], **_: object) -> SimpleNamespace:
        assert command[1] == "lsf"
        return SimpleNamespace(returncode=0, stdout="already-there\n", stderr="")

    with pytest.raises(tool.PublicationError, match="new, empty"):
        tool.publish(root, "r2:bucket/public/new-run", external_inventory=inventory, runner=existing_runner)

    def wrong_size_runner(command: list[str], **_: object) -> SimpleNamespace:
        if command[1] == "lsf":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[1] == "size":
            return SimpleNamespace(returncode=0, stdout='{"count": 1, "bytes": 71}', stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(tool.PublicationError, match="source size mismatch"):
        tool.publish(root, "r2:bucket/public/new-run", external_inventory=inventory, runner=wrong_size_runner)


def test_external_inventory_rejects_local_path_overlap(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    inventory = external_inventory(
        tmp_path,
        [{"path": "summary.txt", "sha256": "a" * 64, "size": 1}],
    )

    with pytest.raises(tool.PublicationError, match="overlap"):
        tool.publish(
            root,
            "r2:bucket/public/new-run",
            external_inventory=inventory,
            runner=lambda *_args, **_kwargs: pytest.fail("local overlap must not invoke rclone"),
        )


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
